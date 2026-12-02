"""Numeric streaming window aggregation with late corrections.

Public surface:

* :class:`FixedWindows`, :class:`SlidingWindows`, :class:`Window` — geometry.
* :class:`Executor` — event-time execution with retractions and corrections.
* Aggregations: :class:`Sum`, :class:`Count`, :class:`Mean` (invertible) and
  :class:`Min`, :class:`Max`, :class:`CountDistinct` (not invertible).
"""

from .aggregations import (Aggregation, Count, CountDistinct, Invertible,
                           Max, Mean, Min, NonInvertible, Sum)
from .executor import Executor, LateDataError
from .results import EmitBatch, WindowResult
from .windows import FixedWindows, SlidingWindows, Window

__all__ = [
    "Aggregation", "Invertible", "NonInvertible",
    "Sum", "Count", "Mean", "Min", "Max", "CountDistinct",
    "FixedWindows", "SlidingWindows", "Window",
    "Executor", "LateDataError", "EmitBatch", "WindowResult",
]
