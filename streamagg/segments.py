"""Shared pre-aggregated summaries over fixed-size event-time segments.

Every configured window family is aligned to one common segment grid (see
``windows.segment_size``).  A sliding window reuses the very same segment
states as its neighbours; a fixed window reuses them too when its bounds
coincide with segments.  This is the "shared summary" that keeps overlapping
windows from each re-reading the same input.

Two storage strategies live side by side, chosen per aggregation:

* **Invertible** aggregations keep only a group state per segment.  A value
  change or deletion is a ``state += delta`` update: O(1), no raw input is
  revisited, and no other segment changes.  The delta is also returned so
  the executor can patch any cached window-level fold with the same
  arithmetic, no matter how many segments the window spans.
* **Non-invertible** aggregations additionally retain the raw values that
  fall in each segment while some open window still references it.  A change
  or deletion rebuilds that one segment's state from the retained values.
  The segment is reported as rebuilt; the executor uses that signal to
  re-fold only the windows whose merged result can actually have moved.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Mapping, Sequence

from .aggregations import Aggregation, Invertible, NonInvertible


@dataclass
class Mutation:
    """What one (or several merged) segment mutation(s) changed.

    ``changed`` lists aggregation indices whose segment state moved.
    ``deltas`` holds, per invertible aggregation, the group delta applied.
    A delta does not depend on the segment's absolute state, so the very same
    delta patches every window that overlaps the touched segment.
    """

    changed: set[int] = field(default_factory=set)
    deltas: dict[int, object] = field(default_factory=dict)

    @classmethod
    def empty(cls) -> "Mutation":
        return cls(set(), {})


class SegmentStore:
    """Per-segment aggregation state plus, when needed, retained raw values.

    Parameters
    ----------
    aggregations:
        Ordered list of aggregations evaluated over the same stream.
    size:
        Segment length in event-time ticks.  Must divide every window bound
        (the executor derives it with ``windows.segment_size``).
    retain_raw:
        Whether raw values are retained for non-invertible aggregations.
        The executor turns this off when every aggregation is invertible,
        since then no raw input is ever needed again.
    """

    def __init__(self, aggregations: Iterable[Aggregation], size: int,
                 *, retain_raw: bool = True) -> None:
        if size <= 0:
            raise ValueError("segment size must be positive")
        self.aggs = list(aggregations)
        self.size = size
        self.inv_idx = [i for i, a in enumerate(self.aggs)
                        if isinstance(a, Invertible)]
        self.non_idx = [i for i, a in enumerate(self.aggs)
                        if isinstance(a, NonInvertible)]
        if any(not isinstance(a, (Invertible, NonInvertible))
               for a in self.aggs):  # pragma: no cover - programming error
            raise TypeError("aggregations must be Invertible or NonInvertible")
        self.retain_raw = retain_raw and bool(self.non_idx)

        self._states: Dict[int, Dict[int, object]] = {
            i: {} for i in self.inv_idx + self.non_idx
        }
        # seg -> {event key: value}; shared by every non-invertible agg.
        self._raw: Dict[int, Dict[object, float]] = {}

        # Diagnostics: how many non-invertible segment states had to be
        # rebuilt from retained values.
        self.rebuilt_segments = 0
        self.rebuilt_aggregations = 0

    # -- introspection -----------------------------------------------------
    def has_invertible(self) -> bool:
        return bool(self.inv_idx)

    def has_non_invertible(self) -> bool:
        return bool(self.non_idx)

    def state(self, agg_index: int, seg: int) -> object:
        return self._states[agg_index].get(seg, self.aggs[agg_index].empty())

    def raw_values(self, seg: int) -> Mapping[object, float]:
        return self._raw.get(seg, {})

    def referenced_segments(self) -> set[int]:
        return {seg for states in self._states.values() for seg in states} | set(self._raw)

    # -- mutations ---------------------------------------------------------
    def add(self, seg: int, key: object, value: float) -> Mutation:
        """Insert one value, returning what changed."""
        m = Mutation()
        for i in self.inv_idx:
            agg: Invertible = self.aggs[i]  # type: ignore[assignment]
            before = self.state(i, seg)
            delta = agg.measure(value)
            after = agg.combine(before, delta)
            self._states[i][seg] = after
            m.deltas[i] = delta
            if after != before:
                m.changed.add(i)
        if self.non_idx:
            if self.retain_raw:
                self._raw.setdefault(seg, {})[key] = value
            for i in self.non_idx:
                agg: NonInvertible = self.aggs[i]  # type: ignore[assignment]
                before = self.state(i, seg)
                after = agg.merge(before, agg.one(value))
                self._states[i][seg] = after
                if after != before:
                    m.changed.add(i)
        return m

    def replace(self, seg: int, key: object, old_value: float,
                new_value: float) -> Mutation:
        """Change one value in place, returning what changed."""
        m = Mutation()
        for i in self.inv_idx:
            agg: Invertible = self.aggs[i]  # type: ignore[assignment]
            before = self.state(i, seg)
            delta = agg.delta(agg.measure(old_value), agg.measure(new_value))
            after = agg.combine(before, delta)
            self._states[i][seg] = after
            m.deltas[i] = delta
            if after != before:
                m.changed.add(i)
        if self.non_idx:
            if self.retain_raw:
                self._raw.setdefault(seg, {})[key] = new_value
            self._rebuild(seg, m.changed)
        return m

    def remove(self, seg: int, key: object, old_value: float) -> Mutation:
        """Delete one value, returning what changed."""
        m = Mutation()
        for i in self.inv_idx:
            agg: Invertible = self.aggs[i]  # type: ignore[assignment]
            before = self.state(i, seg)
            delta = agg.delta(agg.measure(old_value), agg.empty())
            after = agg.combine(before, delta)
            self._states[i][seg] = after
            m.deltas[i] = delta
            if after != before:
                m.changed.add(i)
        if self.non_idx:
            if self.retain_raw:
                self._raw.setdefault(seg, {}).pop(key, None)
            self._rebuild(seg, m.changed)
        return m

    def _rebuild(self, seg: int, changed: set[int]) -> None:
        """Recompute non-invertible segment states from retained raw values."""
        self.rebuilt_segments += 1
        if not self.retain_raw:
            # No retained values: the only sound answer is "cannot rebuild".
            raise RuntimeError(
                "segment state needs rebuilding but raw retention is off; "
                "the executor must configure retain_raw=True when a "
                "non-invertible aggregation is present")
        values = tuple(self._raw.get(seg, {}).values())
        for i in self.non_idx:
            agg: NonInvertible = self.aggs[i]  # type: ignore[assignment]
            before = self.state(i, seg)
            after = agg.state(values)
            self._states[i][seg] = after
            if after != before:
                changed.add(i)
            self.rebuilt_aggregations += 1

    def merge_mutations(self, mutations: Sequence[Mutation]) -> Mutation:
        """Combine deltas from several segments for one window.

        Group deltas add; this is why patching a multi-segment window costs
        the same as patching a one-segment window.
        """
        out = Mutation()
        for m in mutations:
            out.changed |= m.changed
            for i, d in m.deltas.items():
                agg = self.aggs[i]
                if i in out.deltas:
                    out.deltas[i] = agg.combine(out.deltas[i], d)  # type: ignore[attr-defined]
                else:
                    out.deltas[i] = d
        return out

    def drop(self, seg: int) -> None:
        """Forget all state for a segment (no open window references it)."""
        for i in self._states:
            self._states[i].pop(seg, None)
        self._raw.pop(seg, None)

    # -- reads -------------------------------------------------------------
    def fold(self, agg_index: int, segments: Iterable[int]) -> object:
        """Combine this aggregation's segment states over ``segments``."""
        agg = self.aggs[agg_index]
        acc = agg.empty()
        if isinstance(agg, Invertible):
            for seg in segments:
                acc = agg.combine(acc, self.state(agg_index, seg))
        else:
            for seg in segments:
                acc = agg.merge(acc, self.state(agg_index, seg))
        return acc
