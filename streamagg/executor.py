"""Event-time window executor with fixed and sliding windows, retractions,
and late corrections.

Design
------
* One :class:`SegmentStore` on a shared event-time grid serves every window
  family (grid = gcd of all sizes and slides), so overlapping windows reuse
  the same pre-aggregated summaries.
* Windows are created lazily.  A window enters ``open_windows`` the first
  time an input falls in it or a correction touches it, and leaves it exactly
  when the watermark reaches ``end + lateness`` (its *close time*).  Each
  family carries its own ``lateness``, so fixed and sliding windows close at
  different moments even when they share a boundary.
* An open window may be corrected (late append / update / retract).  A closed
  window is frozen: its final results were already exposed and any attempt to
  add to or change it raises :class:`LateDataError`.  "Late data only changes
  still-open results" is enforced, not just intended.
* Corrections are served by two strategies chosen per aggregation:
    - **invertible**: the segment store returns the exact group delta of the
      change; every open window overlapping the touched segment is refreshed
      by patching its cached fold with that same delta (O(1) per window, no
      segment re-read), or by re-folding when there is no cache.
    - **non-invertible**: the changed segment rebuilds its state from retained
      raw values, and the windows overlapping that segment re-fold their
      segment states.  Those windows are recorded as truly re-executed.
* Emissions only happen when the *exposed* value moves.  Appends expose a
  tentative value; later corrections emit an ``update``/``retract`` whose
  ``recomputed`` flag is the executor's measured accounting, never an
  inference.

Retention
---------
For non-invertible aggregations raw values are retained only while a segment
is referenced by an open window.  When the last referencing window closes the
segment is dropped.  This is exactly why a correction can never touch a closed
window: its raw inputs are gone and the window is frozen.
"""

from __future__ import annotations

from typing import Iterable, Sequence

from .aggregations import Aggregation, Invertible
from .results import EmitBatch, WindowResult
from .segments import Mutation, SegmentStore
from .windows import (Window, WindowSpec, segment_ids, segment_size)


class LateDataError(Exception):
    """Raised when an input or correction targets an already-closed window."""

    def __init__(self, window: Window, close_time: int, watermark: int,
                 operation: str) -> None:
        self.window = window
        self.close_time = close_time
        self.watermark = watermark
        self.operation = operation
        super().__init__(
            f"{operation} for {window} arrived at watermark {watermark}; "
            f"window closed at {close_time} and results are final")


_MISSING = object()


class Executor:
    """Executes aggregations over one or more window specifications.

    Parameters
    ----------
    specs:
        ``FixedWindows`` / ``SlidingWindows`` instances sharing a common
        alignment (see ``windows.segment_size``).
    aggregations:
        Any mix of invertible and non-invertible aggregations.
    use_delta_patch:
        For invertible corrections, patch a cached window fold with the
        group delta instead of re-folding the window's segments.  This is
        the cheaper choice when a window spans many segments (sliding
        windows) and corrections repeat; the re-fold path is used when there
        is no cache to patch.
    retain_raw:
        Retain raw values for non-invertible aggregations.  Defaults to
        True only when such an aggregation is configured.
    """

    def __init__(self, specs: Sequence[WindowSpec],
                 aggregations: Iterable[Aggregation], *,
                 use_delta_patch: bool = True,
                 retain_raw: bool | None = None) -> None:
        if not specs:
            raise ValueError("at least one window spec is required")
        self.specs = list(specs)
        self.aggs = list(aggregations)
        self.seg = segment_size(self.specs)
        if retain_raw is None:
            retain_raw = any(not isinstance(a, Invertible) for a in self.aggs)
        self.use_delta_patch = use_delta_patch
        self.store = SegmentStore(self.aggs, self.seg, retain_raw=retain_raw)

        # key -> (ts, value, msg_id) for the current raw value of each key
        self._events: dict[object, tuple[int, float, int]] = {}

        # window -> close time (absolute).  ``open_windows`` is the subset not
        # yet closed; a window is kept in ``_close_at`` after closing so
        # ``is_closed``/``close_time`` remain answerable.
        self.open_windows: set[Window] = set()
        self._close_at: dict[Window, int] = {}
        # Final exposed value per (closed window, agg), kept forever so a
        # closed result can be audited after its cache was freed.
        self._final: dict[tuple[Window, int], float | None] = {}

        # (window, agg) folded state cache and last exposed value.
        self._cache: dict[tuple[Window, int], object] = {}
        self._baseline: dict[tuple[Window, int], float | None] = {}

        self.watermark: int | None = None
        self._seq = 0
        self._msg_id = 0
        self._retained_segments: dict[int, set[object]] = {}

        # Measured re-execution: window -> set of agg tags whose value came
        # from a raw re-fold.
        self.recomputed_windows: dict[Window, set[str]] = {}

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def append(self, key: object, ts: int, value: float) -> EmitBatch:
        """Add ``(key, ts, value)``; a re-sent key becomes an ``update``."""
        op = "update" if key in self._events else "append"
        return self._change(key, ts, value, op)

    def update(self, key: object, ts: int, value: float) -> EmitBatch:
        """Change the value of an existing key (late correction).

        ``ts`` must equal the key's original timestamp: a correction changes
        a value, it does not move a contribution between windows.
        """
        if key not in self._events:
            raise KeyError(f"unknown key {key!r}; use append first")
        orig_ts = self._events[key][0]
        if ts != orig_ts:
            raise ValueError(
                f"update for {key!r} must keep timestamp {orig_ts}, got {ts}")
        return self._change(key, ts, value, "update")

    def retract(self, key: object) -> EmitBatch:
        """Delete an existing key's contribution (late correction)."""
        if key not in self._events:
            raise KeyError(f"unknown key {key!r}")
        ts, _, _ = self._events[key]
        return self._change(key, ts, None, "retract")

    def advance_watermark(self, to: int) -> EmitBatch:
        """Move the watermark to ``to``; close windows due at ``to``."""
        if self.watermark is not None and to < self.watermark:
            raise ValueError(f"watermark cannot move back: {self.watermark} -> {to}")
        self.watermark = to
        closed = self._close_due()
        return EmitBatch(seq=self._next_seq(), operation="advance", ts=to,
                         closed_windows=closed, advanced_to=to)

    # ------------------------------------------------------------------
    # geometry / lifecycle
    # ------------------------------------------------------------------
    def _admit(self, ts: int, operation: str) -> tuple[
            list[tuple[Window, WindowSpec]], list[tuple[Window, WindowSpec]]]:
        """Split the windows containing ``ts`` into (open, closed).

        A correction is admitted if at least one containing window is still
        open; it then changes only those open windows.  Closed windows keep
        their final results untouched.  If *every* containing window has
        closed there is nothing a correction could legitimately change, and
        :class:`LateDataError` is raised.
        """
        open_ws: list[tuple[Window, WindowSpec]] = []
        closed_ws: list[tuple[Window, WindowSpec]] = []
        for window, spec in self._windows_for(ts):
            close_at = window.end + spec.lateness
            if self.watermark is not None and self.watermark >= close_at:
                closed_ws.append((window, spec))
            else:
                open_ws.append((window, spec))
        if not open_ws:
            window, spec = closed_ws[0]
            raise LateDataError(window, window.end + spec.lateness,
                                self.watermark, operation)
        return open_ws, closed_ws

    def _windows_for(self, ts: int) -> list[tuple[Window, WindowSpec]]:
        out: list[tuple[Window, WindowSpec]] = []
        for spec in self.specs:
            for w in spec.windows_containing(ts):
                out.append((w, spec))
        return out

    def _ensure_open(self, window: Window, spec: WindowSpec, ts: int) -> int:
        """Open ``window`` if needed and return its close time.

        Also records every segment state contribution other windows have
        already placed in the window's segments, so the first exposure of
        this window is complete.
        """
        close_at = window.end + spec.lateness
        if window in self.open_windows:
            return close_at
        if self.watermark is not None and self.watermark >= close_at:
            raise LateDataError(window, close_at, self.watermark, "input")
        self.open_windows.add(window)
        self._close_at[window] = close_at
        for i in range(len(self.aggs)):
            self._cache[(window, i)] = self.store.fold(
                i, segment_ids(window, self.seg))
        return close_at

    # ------------------------------------------------------------------
    # mutation core
    # ------------------------------------------------------------------
    def _change(self, key: object, ts: int, value: float | None,
                operation: str) -> EmitBatch:
        if not self._windows_for(ts):
            raise ValueError(f"timestamp {ts} falls in no configured window")
        open_ws, closed_ws = self._admit(ts, operation)
        # Closed windows containing this ts are deliberately not opened; they
        # never observe this change.  Only open windows are (re)opened.
        for window, spec in open_ws:
            self._ensure_open(window, spec, ts)

        old = self._events.get(key)
        mutations: dict[int, Mutation] = {}

        def seg_of(t: int) -> int:
            return t // self.seg * self.seg

        if operation == "append":
            assert value is not None
            seg = seg_of(ts)
            mutations[seg] = self.store.add(seg, key, value)
            self._retain(seg, key)
            self._msg_id += 1
            self._events[key] = (ts, value, self._msg_id)
        elif operation == "update":
            assert value is not None and old is not None
            old_ts, old_val, _ = old
            # ``update`` keeps the timestamp, so both land in the same segment.
            seg = seg_of(ts)
            mutations[seg] = self.store.replace(seg, key, old_val, value)
            self._events[key] = (ts, value, old[2])
        elif operation == "retract":
            assert old is not None
            old_ts, old_val, _ = old
            seg = seg_of(old_ts)
            mutations[seg] = self.store.remove(seg, key, old_val)
            self._release(seg, key)
            del self._events[key]
        else:  # pragma: no cover
            raise ValueError(operation)

        # Merge every touched segment's mutation into one delta-per-agg view.
        merged = self.store.merge_mutations(list(mutations.values()))
        affected = self._affected_windows(set(mutations))
        batch_seq = self._next_seq()
        results = self._refresh(affected, merged, operation)
        return EmitBatch(seq=batch_seq, operation=operation, ts=ts,
                         results=results, closed_windows=[w for w, _ in closed_ws])

    def _retain(self, seg: int, key: object) -> None:
        self._retained_segments.setdefault(seg, set()).add(key)

    def _release(self, seg: int, key: object) -> None:
        keys = self._retained_segments.get(seg)
        if keys is not None:
            keys.discard(key)
            if not keys:
                self._retained_segments.pop(seg, None)

    def _affected_windows(self, segments: set[int]) -> list[Window]:
        """Open windows whose segment range covers a touched segment."""
        out: list[Window] = []
        for w in self.open_windows:
            if any(w.start <= s < w.end for s in segments):
                out.append(w)
        return out

    # ------------------------------------------------------------------
    # refresh + emit
    # ------------------------------------------------------------------
    def _refresh(self, windows: Iterable[Window], merged: Mutation,
                 operation: str) -> list[WindowResult]:
        # Re-execution only has meaning for corrections; an append first
        # exposes a value and is never a raw re-fold the user asked about.
        correcting = operation in ("update", "retract")
        results: list[WindowResult] = []
        for window in sorted(windows):
            for i, agg in enumerate(self.aggs):
                fresh, recomputed = self._state_for(window, i, agg, merged)
                new_val = agg.value(fresh)
                prev = self._baseline.get((window, i), _MISSING)
                if prev is _MISSING:
                    self._baseline[(window, i)] = new_val
                    results.append(self._record(window, agg, new_val, operation,
                                                False))
                    continue
                if new_val == prev:
                    continue
                self._baseline[(window, i)] = new_val
                recomputed = recomputed and correcting
                if recomputed:
                    self.recomputed_windows.setdefault(window, set()).add(agg.tag)
                results.append(self._record(window, agg, new_val, operation,
                                            recomputed))
        return results

    def _state_for(self, window: Window, i: int, agg: Aggregation,
                   merged: Mutation) -> tuple[object, bool]:
        """Return ``(state, recomputed)`` for one aggregation of one window."""
        changed = i in merged.changed
        if isinstance(agg, Invertible):
            if not changed:
                cached = self._cache.get((window, i))
                return (cached if cached is not None
                        else self.store.fold(i, segment_ids(window, self.seg)), False)
            cached = self._cache.get((window, i))
            delta = merged.deltas[i]
            if self.use_delta_patch and cached is not None:
                fresh = agg.combine(cached, delta)
            else:
                fresh = self.store.fold(i, segment_ids(window, self.seg))
            self._cache[(window, i)] = fresh
            return fresh, False
        # Non-invertible: a changed segment means the window must re-fold.
        if changed:
            segs = tuple(segment_ids(window, self.seg))
            fresh = self.store.fold(i, segs)
            self._cache[(window, i)] = fresh
            return fresh, True
        cached = self._cache.get((window, i))
        if cached is None:
            cached = self.store.fold(i, segment_ids(window, self.seg))
            self._cache[(window, i)] = cached
        return cached, False

    def _record(self, window: Window, agg: Aggregation, value: float | None,
                operation: str, recomputed: bool) -> WindowResult:
        return WindowResult(window=window, agg=agg.tag, value=value,
                            seq=self._next_seq(), operation=operation,
                            recomputed=recomputed)

    # ------------------------------------------------------------------
    # close + GC
    # ------------------------------------------------------------------
    def _close_due(self) -> list[Window]:
        if self.watermark is None:
            return []
        due = sorted(w for w in self.open_windows
                     if self._close_at[w] <= self.watermark)
        for w in due:
            self.open_windows.discard(w)
            for i in range(len(self.aggs)):
                if (w, i) in self._baseline:
                    self._final[(w, i)] = self._baseline[(w, i)]
                self._cache.pop((w, i), None)
                self._baseline.pop((w, i), None)
        self._gc_segments()
        return due

    def _gc_segments(self) -> None:
        needed: set[int] = set()
        for w in self.open_windows:
            needed.update(segment_ids(w, self.seg))
        segs = set(self.store.referenced_segments()) | set(self._retained_segments)
        for seg in segs:
            if seg not in needed:
                self.store.drop(seg)
                self._retained_segments.pop(seg, None)

    # ------------------------------------------------------------------
    # query / reporting
    # ------------------------------------------------------------------
    def is_closed(self, window: Window) -> bool:
        close_at = self._close_at.get(window)
        return close_at is not None and self.watermark is not None \
            and self.watermark >= close_at

    def close_time(self, window: Window) -> int:
        return self._close_at[window]

    def result(self, window: Window, agg: Aggregation | str) -> float | None:
        """The window's current exposed value for ``agg``.

        For an open window this is the value last emitted (tentative until it
        closes); for a closed window it is the final value recorded at close.
        """
        tag = agg if isinstance(agg, str) else agg.tag
        i = next(j for j, a in enumerate(self.aggs) if a.tag == tag)
        if window in self.open_windows:
            if (window, i) in self._baseline:
                return self._baseline[(window, i)]
            return self.aggs[i].value(self._cache[(window, i)])
        return self._final.get((window, i))

    def open_results(self) -> dict[tuple[Window, str], float | None]:
        return {(w, a.tag): self.result(w, a)
                for w in self.open_windows for a in self.aggs}

    def reexecuted_windows(self) -> dict[Window, set[str]]:
        """Windows whose exposed value was produced by re-folding raw inputs.

        Exactly the ``(window, agg)`` pairs where a non-invertible
        aggregation's segment state changed and the window's value moved.
        Recorded at emission time, so it is a measurement.
        """
        return {w: set(tags) for w, tags in self.recomputed_windows.items()}

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq
