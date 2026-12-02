"""Window geometry for event-time numeric streams.

A window is the half-open interval ``[start, end)``.  Event timestamps are
integers (``int``) so that close boundaries are exact and easy to test.

Window families
---------------
``FixedWindows``   one tumbling window per ``size`` ticks.
``SlidingWindows`` ``size``-long windows emitted every ``slide`` ticks.

The same :class:`Window` value is produced by both families when their
boundaries coincide, but a ``family`` tag keeps them distinct: two windows
with identical bounds can have different close times if they belong to
different families (or if one family is configured with different lateness).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd
from typing import Iterable, Sequence


def _ceildiv(a: int, b: int) -> int:
    """Integer ceiling division that also works for negative ``a``."""
    return -((-a) // b)


@dataclass(frozen=True, order=True)
class Window:
    """A half-open event-time interval ``[start, end)`` in one family."""

    start: int
    end: int
    family: str = ""

    def __post_init__(self) -> None:
        if self.end <= self.start:
            raise ValueError(f"empty window: [{self.start}, {self.end})")

    @property
    def size(self) -> int:
        return self.end - self.start

    def contains(self, ts: int) -> bool:
        return self.start <= ts < self.end

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        prefix = f"{self.family}:" if self.family else ""
        return f"{prefix}[{self.start},{self.end})"


class FixedWindows:
    """Tumbling windows of ``size`` ticks."""

    kind = "fixed"

    def __init__(self, size: int, *, offset: int = 0, name: str | None = None,
                 min_start: int | None = 0, lateness: int = 0) -> None:
        if size <= 0:
            raise ValueError("size must be positive")
        if lateness < 0:
            raise ValueError("lateness must be non-negative")
        self.size = size
        self.slide = size
        self.offset = offset
        self.name = name or f"fixed{size}"
        self.min_start = min_start
        self.lateness = lateness

    def windows_containing(self, ts: int) -> list[Window]:
        start = self.offset + (ts - self.offset) // self.size * self.size
        if self.min_start is not None and start < self.min_start:
            return []
        return [Window(start, start + self.size, self.name)]

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"FixedWindows(size={self.size}, offset={self.offset}, name={self.name!r})"


class SlidingWindows:
    """Windows of ``size`` ticks starting every ``slide`` ticks.

    With ``min_start`` (default ``0``) windows that would start before the
    epoch are suppressed, which is the usual behaviour of a stream that
    begins at event time zero.  Pass ``min_start=None`` to generate them.
    """

    kind = "sliding"

    def __init__(self, size: int, slide: int, *, offset: int = 0,
                 name: str | None = None, min_start: int | None = 0,
                 lateness: int = 0) -> None:
        if size <= 0:
            raise ValueError("size must be positive")
        if slide <= 0:
            raise ValueError("slide must be positive")
        if lateness < 0:
            raise ValueError("lateness must be non-negative")
        self.size = size
        self.slide = slide
        self.offset = offset
        self.name = name or f"sliding{size}/{slide}"
        self.min_start = min_start
        self.lateness = lateness

    def windows_containing(self, ts: int) -> list[Window]:
        # start = offset + k*slide must satisfy start <= ts < start + size
        k_hi = (ts - self.offset) // self.slide
        k_lo = _ceildiv(ts - self.offset - self.size + 1, self.slide)
        if self.min_start is not None:
            k_min = _ceildiv(self.min_start - self.offset, self.slide)
            k_lo = max(k_lo, k_min)
        return [
            Window(self.offset + k * self.slide,
                   self.offset + k * self.slide + self.size,
                   self.name)
            for k in range(k_lo, k_hi + 1)
        ]

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (f"SlidingWindows(size={self.size}, slide={self.slide}, "
                f"offset={self.offset}, name={self.name!r})")


WindowSpec = FixedWindows | SlidingWindows


def segment_size(specs: Sequence[WindowSpec]) -> int:
    """Granularity of the shared pre-aggregated summaries.

    It is the greatest common divisor of every window size and slide, so all
    window boundaries in every family land on segment boundaries.  With
    ``fixed(10)`` and ``sliding(15, 5)`` this is 5: two sliding windows can
    share the five-tick summaries they overlap on.
    """
    if not specs:
        raise ValueError("at least one window spec is required")
    g = 0
    for spec in specs:
        g = gcd(g, spec.size)
        g = gcd(g, getattr(spec, "slide", spec.size))
    for spec in specs:
        if spec.offset % g != 0:
            raise ValueError(
                f"offset {spec.offset} of {spec.name!r} is not aligned to "
                f"shared segment size {g}; use a common alignment")
    return g


def segment_ids(window: Window, seg: int) -> Iterable[int]:
    """Yield the starts of the shared segments composing ``window``."""
    if window.start % seg or window.end % seg:  # pragma: no cover - guarded by segment_size
        raise ValueError(f"window {window} is not aligned to segment size {seg}")
    yield from range(window.start, window.end, seg)


def window_span(windows: Iterable[Window]) -> tuple[int, int] | None:
    """Smallest interval covering ``windows`` (useful for GC)."""
    spans = [(w.start, w.end) for w in windows]
    if not spans:
        return None
    return min(s for s, _ in spans), max(e for _, e in spans)
