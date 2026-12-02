"""Aggregations, split into those a correction can *subtract* and those it cannot.

Every aggregation reduces a list of values to a single ``state``.  The
executor keeps a pre-aggregated state per shared segment (see
``segments.py``).  What happens when a late correction changes one segment
depends on a single question:

    *Can the segment state be updated by applying a delta, without re-reading
    the other inputs?*

``Invertible`` aggregations answer yes.  Their state is a group
(``+``/``-``), so ``seg_state' = seg_state - old + new``.  Correcting a value
costs O(1) and every still-open window that overlaps the segment is
refreshed by folding a handful of segment states — no window is re-executed
from raw input.

``NonInvertible`` aggregations answer no: there is no ``-`` such as
``count(distinct)`` or ``min``.  ``new_state = f(new_values)`` is computed
from remaining raw values.  The executor therefore *retains raw values for
open windows only* (see ``StateStore``) and rebuilds the affected windows
from them.  Once a window closes its raw inputs are dropped and a
late input for it is refused, so a correction can never silently skip the
recomputation it would have needed.

The two strategies are interchangeable to callers: the same ``add``/``remove``
API, the difference is only *how much work* a correction triggers and what is
retained.
"""

from __future__ import annotations

import abc
from typing import Iterable


class Aggregation(abc.ABC):
    """Abstract reducer over a stream of numeric values.

    ``tag`` gives the state a stable, human-readable identity, which lets the
    executor (and the tests) tell a sum's segment state from a min's.
    """

    tag: str = "?"

    @abc.abstractmethod
    def state(self, values: Iterable[float]) -> object:
        """Fold ``values`` into an opaque state."""

    @abc.abstractmethod
    def value(self, state: object) -> float | None:
        """The user-facing result of ``state``."""


class Invertible(Aggregation):
    """State is a group element: deltas can be applied without re-reading."""

    @abc.abstractmethod
    def measure(self, value: float) -> object:
        """Map a raw value into the state's group representation."""

    @abc.abstractmethod
    def empty(self) -> object:
        """The identity state (no values seen)."""

    @abc.abstractmethod
    def combine(self, left: object, right: object) -> object:
        """Group addition, ``left + right``."""

    @abc.abstractmethod
    def delta(self, old: object, new: object) -> object:
        """``new - old``, applied by :meth:`Invertible.combine`."""

    # -- convenience: the three operations are sufficient for every caller --
    def state(self, values: Iterable[float]) -> object:
        acc = self.empty()
        for v in values:
            acc = self.combine(acc, self.measure(v))
        return acc


class NonInvertible(Aggregation):
    """No inverse exists; the only correct update is re-folding raw values."""

    @abc.abstractmethod
    def merge(self, left: object, right: object) -> object:
        """Combine two disjoint partial states into the state of their union.

        This is *not* a group operation — ``merge(merge(a,b),c)`` gives the
        right answer for disjoint inputs, but there is no ``unmerge``.
        """

    def state(self, values: Iterable[float]) -> object:
        acc = self.empty()
        for v in values:
            acc = self.merge(acc, self.one(v))
        return acc

    def one(self, value: float) -> object:
        return self.state([value])

    @abc.abstractmethod
    def empty(self) -> object: ...


# ---------------------------------------------------------------------------
# Invertible aggregations
# ---------------------------------------------------------------------------


class Sum(Invertible):
    tag = "sum"

    def __init__(self) -> None:
        self._count = 0  # distinct *slots* contributing, for count-like use

    def measure(self, value: float) -> object:
        return float(value)

    def empty(self) -> object:
        return 0.0

    def combine(self, left: object, right: object) -> object:
        return left + right

    def delta(self, old: object, new: object) -> object:
        return new - old

    def value(self, state: object) -> float | None:
        return float(state)


class Count(Invertible):
    """Number of inputs.  Each contribution is a fixed ``1`` per slot."""

    tag = "count"

    def measure(self, value: float) -> object:
        return 1

    def empty(self) -> object:
        return 0

    def combine(self, left: object, right: object) -> object:
        return left + right

    def delta(self, old: object, new: object) -> object:
        return new - old

    def value(self, state: object) -> float | None:
        return float(state)


class Mean(Invertible):
    """Arithmetic mean, carried as ``(sum, count)``."""

    tag = "mean"

    def measure(self, value: float) -> object:
        return (float(value), 1)

    def empty(self) -> object:
        return (0.0, 0)

    def combine(self, left: object, right: object) -> object:
        return (left[0] + right[0], left[1] + right[1])

    def delta(self, old: object, new: object) -> object:
        return (new[0] - old[0], new[1] - old[1])

    def value(self, state: object) -> float | None:
        total, count = state
        return total / count if count else None


# ---------------------------------------------------------------------------
# Non-invertible aggregations
# ---------------------------------------------------------------------------


class Min(NonInvertible):
    tag = "min"

    def empty(self) -> object:
        return None

    def one(self, value: float) -> object:
        return float(value)

    def merge(self, left: object, right: object) -> object:
        if left is None:
            return right
        if right is None:
            return left
        return min(left, right)

    def value(self, state: object) -> float | None:
        return state


class Max(NonInvertible):
    tag = "max"

    def empty(self) -> object:
        return None

    def one(self, value: float) -> object:
        return float(value)

    def merge(self, left: object, right: object) -> object:
        if left is None:
            return right
        if right is None:
            return left
        return max(left, right)

    def value(self, state: object) -> float | None:
        return state


class CountDistinct(NonInvertible):
    """Distinct raw values, carried as a ``frozenset``.

    ``merge`` on disjoint partial sets is sound, but ``frozenset`` has no
    inverse: removing the last copy of a value from one segment is invisible
    if another segment still holds it.  Hence NonInvertible.
    """

    tag = "count_distinct"

    def empty(self) -> object:
        return frozenset()

    def one(self, value: float) -> object:
        return frozenset({float(value)})

    def merge(self, left: object, right: object) -> object:
        return left | right

    def value(self, state: object) -> float | None:
        return float(len(state))
