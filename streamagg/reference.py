"""A deliberately naive reference model.

It recomputes everything from raw inputs every time: no shared summaries, no
incremental state, no caching.  Tests use it to audit the executor's output
(closed boundaries and merged results) and to justify the incremental
strategies.
"""

from __future__ import annotations

from typing import Iterable, Sequence

from .aggregations import Aggregation
from .windows import Window, WindowSpec


class Reference:
    def __init__(self, specs: Sequence[WindowSpec],
                 aggregations: Iterable[Aggregation]) -> None:
        self.specs = list(specs)
        self.aggs = list(aggregations)
        # key -> (ts, value)
        self.events: dict[object, tuple[int, float]] = {}
        self.watermark: int | None = None

    def set(self, key: object, ts: int, value: float) -> None:
        self.events[key] = (ts, value)

    def retract(self, key: object) -> None:
        self.events.pop(key, None)

    def advance(self, to: int) -> None:
        self.watermark = to

    def windows(self, ts: int) -> list[Window]:
        out: list[Window] = []
        for spec in self.specs:
            out.extend(spec.windows_containing(ts))
        return out

    def close_time(self, window: Window) -> int:
        for spec in self.specs:
            if window.family == spec.name:
                return window.end + spec.lateness
        raise KeyError(window.family)

    def is_closed(self, window: Window) -> bool:
        return (self.watermark is not None
                and self.watermark >= self.close_time(window))

    def all_open_windows(self) -> list[Window]:
        seen: dict[Window, None] = {}
        for _key, (ts, _v) in self.events.items():
            for w in self.windows(ts):
                if not self.is_closed(w):
                    seen[w] = None
        return sorted(seen)

    def value(self, window: Window, agg: Aggregation) -> float | None:
        values = (v for ts, v in self.events.values() if window.contains(ts))
        return agg.value(agg.state(values))

    def snapshot(self) -> dict[tuple[Window, str], float | None]:
        out: dict[tuple[Window, str], float | None] = {}
        for w in self.all_open_windows():
            for agg in self.aggs:
                out[(w, agg.tag)] = self.value(w, agg)
        return out
