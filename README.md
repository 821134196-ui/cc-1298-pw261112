# streamagg — event-time numeric window executor

A small, dependency-free Python library that executes numeric aggregations
over **fixed (tumbling)** and **sliding** event-time windows on one stream,
where inputs can arrive **late** and can be **corrected or retracted**.

```
pip install pytest            # only to run the tests
python -m streamagg.demo      # walkthrough with late corrections
python -m pytest tests -q
```

## What it guarantees

1. **Shared summaries.** One segment store on a common event-time grid
   (`gcd` of all sizes/slides) feeds every window family. Overlapping sliding
   windows read the *same* per-segment states instead of re-scanning inputs.
2. **Per-window close times.** A window closes when the watermark reaches
   `end + lateness`; each family carries its own `lateness`, so a fixed and a
   sliding window with identical bounds can close at different moments. A
   segment is retained until the **last** open window overlapping it closes.
3. **Corrections only affect open windows.** A late correction is admitted
   when at least one containing window is still open. It changes only those;
   closed windows keep their final emitted value. If every containing window
   has closed, the correction is refused (`LateDataError`) — there is nothing
   legitimate left to change.
4. **Selective emission.** A correction emits a record only for
   `(window, agg)` pairs whose *exposed* value actually moves. A retraction
   that leaves `min` unchanged emits nothing for `min`.

## Two aggregation strategies

The executor asks one question per aggregation: *can a correction be applied
as a group delta without re-reading inputs?*

| aggregation | kind | correction cost |
|---|---|---|
| `Sum`, `Count`, `Mean` | `Invertible` | O(1) delta; every open window patched via its cached fold |
| `Min`, `Max`, `CountDistinct` | `NonInvertible` | segment rebuilt from retained raw values; overlapping windows re-fold |

- **Invertible** state is a group (`+`/`-`). `seg_state' = seg_state - old +
  new`. The returned delta does not depend on the segment's absolute state, so
  the *same* delta patches any window overlapping it — a sliding window
  spanning many segments is still one `cached + delta`.
- **Non-invertible** state has no inverse. The segment keeps the raw values
  that fall in it while it is referenced by an open window, and rebuilds from
  them. Retention is dropped at close, which is precisely why a correction
  can never reach a closed window: its raw inputs are gone and the window is
  frozen.

**Choosing between recompute and cache.** `use_delta_patch=True` (default)
patches a cached window fold with the group delta. This is the cheaper option
when corrections repeat over sliding windows that span many segments.
`use_delta_patch=False` re-folds the window's segments instead — the right
call when there is no warm cache (each window is touched once) or when the
cached state would be larger than re-reading a few segments. Both paths
produce identical values; `test_use_delta_patch_equals_refold` pins that.

Raw retention is also chosen automatically: it is enabled only if a
non-invertible aggregation is configured. With an all-invertible pipeline the
executor retains **no** raw values at all.

## Reporting what was re-executed

Every emitted `WindowResult` carries `recomputed`: `True` iff its value came
from a non-invertible re-fold during a correction. The executor accumulates
these at emission time:

```python
ex.reexecuted_windows()   # {Window(...): {"min", "count_distinct"}, ...}
ex.store.rebuilt_segments # segments whose state was rebuilt from raw values
```

`reexecuted_windows()` is a measurement, not an inference: an entry exists
only where a non-invertible segment state changed *and* the window's exposed
value subsequently moved, causing a record to be emitted.

## Verification

`streamagg/reference.py` is a deliberately naive model that recomputes
everything from raw inputs each time. The test suite drives a randomized
schedule of appends (on-time and late), updates, retractions and watermark
advances across fixed and sliding families, and after **every step** checks:

- every open window / aggregation equals the reference value;
- every correction batch contains exactly the `(window, agg)` pairs whose
  reference value moved, each with the reference's new value;
- after a window closes, its value equals the reference's and never changes.

Run with `python -m pytest tests -q`.

## API sketch

```python
from streamagg import Executor, FixedWindows, SlidingWindows, Sum, Min

ex = Executor(
    [FixedWindows(10, name="f10", lateness=0),
     SlidingWindows(20, 5, name="s20/5", lateness=2)],
    [Sum(), Min()],
)
ex.append("a", 3, 5)                 # tentative value emitted
ex.update("a", 3, 11)                # correction: +6 to every open window
ex.advance_watermark(10)             # f10[0,10) closes and becomes immutable
ex.result(Window(0, 10, "f10"), Sum)
```
