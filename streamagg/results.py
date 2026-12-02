"""Result records emitted by the executor."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from .windows import Window


@dataclass
class WindowResult:
    """Latest value of one aggregation for one window.

    ``seq`` increases monotonically across every emission of the run, so a
    consumer can order updates without knowing about the window or which
    correction caused it.  ``operation`` is ``"append"`` for a new input,
    ``"update"`` for a changed value, ``"retract"`` for a deleted value.

    ``recomputed`` is True when the aggregation's state for this window had
    to be produced by re-folding raw inputs (a non-invertible correction);
    False when it came from incremental group arithmetic.  This is the
    executor's own accounting of re-execution, not a guess.
    """

    window: Window
    agg: str
    value: float | None
    seq: int
    operation: str
    recomputed: bool = False
    reason: str = ""

    def key(self) -> tuple[Window, str]:
        return (self.window, self.agg)

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        tag = "recomputed" if self.recomputed else "incremental"
        return (f"#{self.seq} {self.window}[{self.agg}]={self.value} "
                f"({self.operation}, {tag})")


@dataclass
class EmitBatch:
    """Emission caused by exactly one input message."""

    seq: int                     # input sequence number
    operation: str
    ts: int
    results: list[WindowResult] = field(default_factory=list)
    # Results emitted for append were already visible before this batch as
    # tentative values; ``tentative`` records them so callers can ignore them.
    tentative: bool = False
    closed_windows: list[Window] = field(default_factory=list)
    advanced_to: int | None = None

    def by_window(self) -> Mapping[tuple[Window, str], WindowResult]:
        return {(r.window, r.agg): r for r in self.results}

    def recomputed_results(self) -> list[WindowResult]:
        return [r for r in self.results if r.recomputed]
