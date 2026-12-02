"""Executable walkthrough: late corrections across several windows.

Run with ``python -m streamagg.demo`` (or ``python streamagg/demo.py``).
It prints every emission, the window close schedule, and finally the
windows that were *actually re-executed* by a non-invertible correction.
"""

from __future__ import annotations

from .aggregations import CountDistinct, Min, Sum
from .executor import Executor
from .windows import FixedWindows, SlidingWindows


def show(label: str, batch) -> None:
    print(f"\n== {label} ==")
    if not batch.results and not batch.closed_windows:
        print("  (no result changes)")
    for r in batch.results:
        print("  " + str(r))
    for w in batch.closed_windows:
        print(f"  closed {w}")


def main() -> None:
    specs = [
        FixedWindows(10, name="f10", lateness=0),
        SlidingWindows(20, 5, name="s20/5", lateness=2),
    ]
    ex = Executor(specs, [Sum(), Min(), CountDistinct()])
    print("shared segment grid:", ex.seg, "ticks")

    # On-time inputs; each append exposes a tentative value.
    for key, ts, v in [("a", 2, 4), ("b", 6, 9), ("c", 11, 2), ("d", 17, 7)]:
        show(f"append {key}=({ts},{v})", ex.append(key, ts, v))

    show("watermark -> 8", ex.advance_watermark(8))
    print("  open:", sorted(map(str, ex.open_windows)))

    # A late correction for ts=6: it is still inside f10[0,10) (which closes
    # at 10) and inside sliding windows [0,20) and [5,25).  Sum moves by
    # group delta; Min and count_distinct must re-fold.  Note the sliding
    # window [5,25) closes at 27, later than f10's 10.
    show("LATE update b: 9 -> 15", ex.update("b", 6, 15))

    # Another late correction, now at ts=2: also inside [0,20).
    show("LATE update a: 4 -> 10", ex.update("a", 2, 10))

    show("watermark -> 10 (f10 closes)", ex.advance_watermark(10))
    print("  open:", sorted(map(str, ex.open_windows)))

    # ts=11 is in f10[10,20) (closed at 20) and the sliding windows
    # [0,20)/[5,25)/[10,30).  After wm=20 the fixed window is frozen.
    show("watermark -> 20 (f10 [10,20) closes)",
         ex.advance_watermark(20))
    # s20/5 [0,20) closes at 22 (lateness=2), so ts=11 is still in an open
    # window and the correction is admitted.  f10[10,20) is frozen and must
    # not change; only the still-open sliding windows move.
    fixed_before = ex.result(specs[0].windows_containing(11)[0], Sum())
    show("LATE update c: 2 -> 1", ex.update("c", 11, 1))
    assert ex.result(specs[0].windows_containing(11)[0], Sum()) == fixed_before

    # A correction whose timestamp is contained *only* by closed windows is
    # refused: there is nothing legitimate left to change.
    ex.advance_watermark(30)
    try:
        ex.update("d", 17, 3)
    except Exception as exc:  # LateDataError
        print(f"\n== fully-late update for d rejected ==\n  {exc}")

    print("\n== windows actually re-executed (raw re-fold) ==")
    for w, tags in sorted(ex.reexecuted_windows().items()):
        print(f"  {w}  aggs={sorted(tags)}")
    print("\nsegment rebuilds:", ex.store.rebuilt_segments,
          "non-invertible segment recomputations:", ex.store.rebuilt_aggregations)


if __name__ == "__main__":  # pragma: no cover
    main()
