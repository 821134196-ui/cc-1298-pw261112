import random

from streamagg import (Count, CountDistinct, Executor, FixedWindows,
                       LateDataError, Max, Mean, Min, SlidingWindows, Sum, Window)
from streamagg.reference import Reference

import pytest


def latest(batch):
    """Last emitted value per (window, agg) in a batch."""
    out = {}
    for r in batch.results:
        out[(r.window, r.agg)] = r
    return out


def all_current(ex, ref):
    """Every open window's value must match the reference model."""
    assert ex.watermark == ref.watermark
    for win in sorted(ex.open_windows):
        for agg in ex.aggs:
            got = latest_value(ex, win, agg)
            assert got == ref.value(win, agg), (win, agg.tag, got, ref.value(win, agg))


def latest_value(ex, win, agg):
    return ex.result(win, agg)


def assert_correction_batch(ex, ref, batch, before_snapshot, operation, key):
    """Audit a correction batch against the pre-correction reference snapshot.

    For every emitted record the value must equal the reference's new value
    for that window.  Every (still-open) window whose reference value actually
    moved *must* be present in the batch; every window whose value did not
    move must be absent.
    """
    new = {(w, agg.tag): ref.value(w, agg)
           for w in ex.open_windows for agg in ex.aggs}
    emitted = {(r.window, r.agg) for r in batch.results}
    moved = {k for k, v in new.items()
             if before_snapshot.get(k, _ABSENT) != v}
    assert emitted == moved, (operation, key, emitted, moved)
    for r in batch.results:
        assert r.value == new[(r.window, r.agg)], r
        assert r.operation == operation


_ABSENT = object()


# ---------------------------------------------------------------------------
# geometry
# -------------------------------------------------------------------------


def test_fixed_windows_containing():
    fx = FixedWindows(10, name="f10")
    assert [w.start for w in fx.windows_containing(0)] == [0]
    assert [w.start for w in fx.windows_containing(9)] == [0]
    assert [w.start for w in fx.windows_containing(10)] == [10]
    assert [w.start for w in fx.windows_containing(-1)] == []


def test_sliding_windows_containing():
    sw = SlidingWindows(20, 5, name="s")
    assert [w.start for w in sw.windows_containing(0)] == [0]
    assert [w.start for w in sw.windows_containing(4)] == [0]
    assert [w.start for w in sw.windows_containing(5)] == [0, 5]
    assert [w.start for w in sw.windows_containing(19)] == [0, 5, 10, 15]
    assert [w.start for w in sw.windows_containing(20)] == [5, 10, 15, 20]
    assert [w.start for w in sw.windows_containing(24)] == [5, 10, 15, 20]


def test_sliding_windows_odd_size():
    sw = SlidingWindows(7, 3, name="s")
    assert [w.start for w in sw.windows_containing(0)] == [0]
    assert [w.start for w in sw.windows_containing(3)] == [0, 3]
    assert [w.start for w in sw.windows_containing(6)] == [0, 3, 6]
    assert [w.start for w in sw.windows_containing(7)] == [3, 6]
    assert [w.start for w in sw.windows_containing(20)] == [15, 18]


# ---------------------------------------------------------------------------
# basic execution + shared summaries
# ---------------------------------------------------------------------------


def test_fixed_and_sliding_share_summaries_and_values():
    ex = Executor([FixedWindows(10, name="f10"),
                   SlidingWindows(20, 5, name="s20/5")],
                  [Sum(), Count()])
    ex.append("a", 3, 5)
    ex.append("b", 7, 9)
    ex.append("c", 12, 1)
    # f10 [0,10) keeps {3:5, 7:9}; s20/5 [0,20) sees all three.
    assert latest_value(ex, Window(0, 10, "f10"), ex.aggs[0]) == 14
    assert latest_value(ex, Window(0, 20, "s20/5"), ex.aggs[0]) == 15
    # s20/5 [5,25) sees {7:9, 12:1}
    assert latest_value(ex, Window(5, 25, "s20/5"), ex.aggs[0]) == 10


def test_shared_segment_reused_not_recounted():
    """One segment feeds two overlapping sliding windows exactly once."""
    ex = Executor([SlidingWindows(10, 5, name="s")], [Sum()])
    ex.append("a", 2, 1)
    # [0,10) contains segment 0; [5,15) does not.  Add at ts=5 -> segment 5.
    ex.append("b", 5, 2)
    # segment 0 and segment 5 are both referenced because windows [0,10) and
    # [5,15) exist; segment 5 belongs to both [0,10) and [5,15).
    assert latest_value(ex, Window(0, 10, "s"), ex.aggs[0]) == 3
    assert latest_value(ex, Window(5, 15, "s"), ex.aggs[0]) == 2
    # Segment 5's state is a single object shared by both windows.
    assert ex.store.state(0, 5) == 2


# ---------------------------------------------------------------------------
# close boundaries
# ---------------------------------------------------------------------------


def test_close_boundary_semantics():
    ex = Executor([FixedWindows(10, name="f10")], [Sum()])
    ex.append("a", 5, 1)
    assert not ex.is_closed(Window(0, 10, "f10"))
    ex.advance_watermark(9)
    assert not ex.is_closed(Window(0, 10, "f10"))
    ex.advance_watermark(10)          # close_time = end + lateness = 10
    assert ex.is_closed(Window(0, 10, "f10"))
    assert Window(0, 10, "f10") not in ex.open_windows
    with pytest.raises(LateDataError):
        ex.append("b", 9, 2)
    with pytest.raises(LateDataError):
        ex.update("a", 5, 10)
    with pytest.raises(LateDataError):
        ex.retract("a")


def test_lateness_delays_close_per_family():
    ex = Executor([FixedWindows(10, name="f10", lateness=0),
                   SlidingWindows(10, 10, name="s10", lateness=3)],
                  [Sum()])
    ex.append("a", 5, 1)
    ex.advance_watermark(10)
    assert ex.is_closed(Window(0, 10, "f10"))
    assert not ex.is_closed(Window(0, 10, "s10"))
    # ts=5 lies in both families: f10 has closed, s10 is still open until 13.
    # The correction is admitted and only the open sliding window changes.
    fixed_final = ex.result(Window(0, 10, "f10"), Sum())
    b = ex.update("a", 5, 4)            # +3
    assert ex.result(Window(0, 10, "f10"), Sum()) == fixed_final  # frozen
    assert ex.result(Window(0, 10, "s10"), Sum()) == 4
    assert {r.window for r in b.results} == {Window(0, 10, "s10")}
    # Once every containing window is closed the correction is refused.
    ex.advance_watermark(13)
    assert ex.is_closed(Window(0, 10, "s10"))
    with pytest.raises(LateDataError):
        ex.update("a", 5, 9)


def test_last_referencing_window_controls_segment_lifetime():
    """A segment stays retained until every overlapping window closes."""
    ex = Executor([FixedWindows(10, name="f10", lateness=0),
                   SlidingWindows(20, 10, name="s20/10", lateness=0)],
                  [Min()])
    ex.append("a", 3, 5)
    # f10 [0,10) and s20 [0,20) both open, both reference segment 0.
    ex.advance_watermark(10)
    assert Window(0, 10, "f10") not in ex.open_windows
    assert Window(0, 20, "s20/10") in ex.open_windows
    # segment 0 must survive: s20/10 still needs it.
    assert 0 in ex.store.referenced_segments()
    assert ex.store.raw_values(0) == {"a": 5}
    ex.advance_watermark(20)
    assert 0 not in ex.store.referenced_segments()
    with pytest.raises(LateDataError):
        ex.retract("a")             # both windows closed now


# ---------------------------------------------------------------------------
# corrections, both strategies, cross-window
# ---------------------------------------------------------------------------


def test_correction_emits_only_when_exposed_value_moves():
    """A retraction that leaves min/max unchanged emits nothing for them."""
    ex = Executor([FixedWindows(10, name="f")], [Sum(), Min(), Max()])
    ex.append("a", 3, 5)
    ex.append("b", 4, 4)
    b = ex.update("b", 4, 2)           # min -> b(2) moves; max stays a(5)
    got = latest(b)
    w = Window(0, 10, "f")
    assert w in ex.open_windows
    assert got[(w, "sum")].value == 7
    assert got[(w, "min")].value == 2
    assert (w, "max") not in got       # exposed max unchanged -> no record
    assert ex.result(w, "max") == 5


def test_fixed_and_sliding_share_one_segment_state():
    ex = Executor([FixedWindows(10, name="f10"),
                   SlidingWindows(10, 5, name="s10/5")], [Sum()])
    ex.append("a", 3, 1)
    # ts=3 is in fixed [0,10) and sliding [0,10); both must read the same
    # segment 0 state (one value, not double counted).
    assert ex.store.state(0, 0) == 1
    assert ex.result(Window(0, 10, "f10"), Sum()) == 1
    assert ex.result(Window(0, 10, "s10/5"), Sum()) == 1


def test_update_affects_every_overlapping_open_window():
    ex = Executor([FixedWindows(10, name="f10"),
                   SlidingWindows(20, 5, name="s20/5")],
                  [Sum()])
    ex.append("a", 3, 5)
    b = ex.update("a", 3, 11)
    assert b.operation == "update"
    got = latest(b)
    # a=3 is in f10 [0,10) and s20/5 [0,20); both must move by +6.
    assert got[(Window(0, 10, "f10"), "sum")].value == 11
    assert got[(Window(0, 20, "s20/5"), "sum")].value == 11
    assert all(r.recomputed is False for r in b.results)  # invertible


def test_update_does_not_touch_windows_it_does_not_overlap():
    ex = Executor([FixedWindows(10, name="f10")], [Sum()])
    ex.append("a", 3, 1)
    ex.append("b", 13, 2)
    b = ex.update("b", 13, 9)
    touched = {r.window for r in b.results}
    assert touched == {Window(10, 20, "f10")}


def test_retract_pushes_value_back_down_and_recomputes_min():
    ex = Executor([SlidingWindows(20, 5, name="s")], [Min(), Max()])
    ex.append("a", 3, 5)
    ex.append("b", 7, 1)
    b = ex.retract("b")
    got = latest(b)
    w = Window(0, 20, "s")
    assert got[(w, "min")].value == 5
    assert got[(w, "min")].recomputed is True     # min cannot subtract
    # max was already 5 from "a"; retracting "b" (value 1) cannot move it,
    # so no max record is emitted at all.
    assert (w, "max") not in got
    assert ex.result(w, "max") == 5
    # ts=7 also lies in the next sliding window [5,25); a window that never
    # saw b (e.g. [10,30)) must not emit at all.
    assert {r.window for r in b.results} == {Window(0, 20, "s"),
                                             Window(5, 25, "s")}


def test_retract_of_duplicate_value_leaves_min_unchanged_no_emit():
    ex = Executor([FixedWindows(10, name="f")], [Min()])
    ex.append("a", 3, 5)
    ex.append("b", 4, 5)
    b = ex.retract("a")
    assert b.results == []          # exposed min stays 5 -> nothing moves


def test_invertible_correction_reexecutes_nothing():
    ex = Executor([SlidingWindows(30, 5, name="s")],
                  [Sum(), Count(), Mean()])
    for i in range(0, 20):
        ex.append(f"k{i}", i, i + 1)
    b = ex.update("k3", 3, 100)
    assert b.results
    assert not b.recomputed_results()
    assert ex.reexecuted_windows() == {}


def test_non_invertible_correction_names_windows_reexecuted():
    ex = Executor([FixedWindows(10, name="f"),
                   SlidingWindows(20, 5, name="s")],
                  [Sum(), Min()])
    ex.append("a", 3, 5)
    ex.append("b", 7, 1)
    b = ex.retract("b")             # ts=7 is in f[0,10), s[0,20), s[5,25)
    rr = ex.reexecuted_windows()
    assert rr == {
        Window(0, 10, "f"): {"min"},
        Window(0, 20, "s"): {"min"},
        Window(5, 25, "s"): {"min"},
    }
    # Sum is invertible: its records must be marked incremental.
    for r in b.results:
        if r.agg == "sum":
            assert r.recomputed is False
        else:
            assert r.recomputed is True


def test_recomputation_count_tracks_segments_not_windows():
    ex = Executor([SlidingWindows(40, 5, name="s")], [Min()])
    for i, ts in enumerate(range(0, 40, 5)):
        ex.append(f"k{i}", ts, ts)
    ex.update("k1", 5, -1)          # only segment 5 rebuilt
    assert ex.store.rebuilt_segments == 1
    # But the value moved in every open window overlapping segment 5:
    # 40/5 + 1 = 9 sliding windows exist, but only two contain ts=5:
    # [5,45) (first one) and [0,40) (last one).
    moved = [w for w in ex.open_windows if w.contains(5)]
    assert len(moved) == 2
    assert set(ex.reexecuted_windows()) == {Window(0, 40, "s"), Window(5, 45, "s")}


def test_shared_segment_retention_when_only_one_window_closed():
    """A segment shared by a closed and an open window keeps all its raw
    values, so a rebuild for the open window still sees the closed one's
    contribution, while the closed window's final stays frozen."""
    ex = Executor([FixedWindows(10, name="f10", lateness=0),
                   SlidingWindows(40, 5, name="s40/5", lateness=0)], [Min()])
    ex.append("a", 3, 5)
    ex.append("b", 8, 2)
    ex.advance_watermark(10)                 # f10 closed; s40 still open
    assert ex.is_closed(Window(0, 10, "f10"))
    assert dict(ex.store.raw_values(0)) == {"a": 5}
    assert dict(ex.store.raw_values(5)) == {"b": 2}
    ex.update("a", 3, 9)                      # rebuild segment 0
    assert dict(ex.store.raw_values(0)) == {"a": 9}
    assert dict(ex.store.raw_values(5)) == {"b": 2}   # untouched, retained
    assert ex.result(Window(0, 10, "f10"), Min()) == 2   # frozen
    assert ex.result(Window(0, 40, "s40/5"), Min()) == 2  # sees a and b
    ex.update("b", 8, 1)                     # rebuild segment 5
    assert ex.result(Window(0, 40, "s40/5"), Min()) == 1
    assert ex.result(Window(0, 10, "f10"), Min()) == 2   # still frozen


def test_use_delta_patch_equals_refold():
    a = Executor([SlidingWindows(30, 5, name="s")], [Sum()],
                 use_delta_patch=True)
    b = Executor([SlidingWindows(30, 5, name="s")], [Sum()],
                 use_delta_patch=False)
    for ex in (a, b):
        for i, ts in enumerate(range(0, 25, 3)):
            ex.append(f"k{i}", ts, ts + 1)
        ex.update("k2", 6, 50)
        ex.retract("k0")
    assert a.reexecuted_windows() == b.reexecuted_windows() == {}
    for w in sorted(a.open_windows):
        assert latest_value(a, w, a.aggs[0]) == latest_value(b, w, b.aggs[0])


# ---------------------------------------------------------------------------
# cross-window audit: random schedule vs reference model
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(12))
def test_random_schedule_matches_reference(seed):
    rng = random.Random(seed)
    specs = [FixedWindows(10, name="f10", lateness=rng.choice([0, 0, 2]),
                          offset=0),
             SlidingWindows(rng.choice([30, 40]), rng.choice([5, 10]),
                            name="s", lateness=rng.choice([0, 1, 3]))]
    aggs = [Sum(), Count(), Mean(), Min(), Max(), CountDistinct()]
    ex = Executor(specs, aggs)
    ref = Reference(specs, aggs)

    keys = [f"k{i}" for i in range(12)]
    live: dict[str, int] = {}
    seen_late = 0
    next_ts = 0
    for step in range(120):
        r = rng.random()
        # Sequence of actions with a mix of on-time and late arrivals.
        if r < 0.15 and live:
            k = rng.choice(list(live))
            before = {(w, a.tag): ref.value(w, a)
                      for w in ex.open_windows for a in ex.aggs}
            batch = None
            try:
                batch = ex.retract(k)
            except LateDataError:
                pass
            else:
                ref.retract(k)
                assert_correction_batch(ex, ref, batch, before, "retract", k)
                del live[k]
        elif r < 0.45 and live:
            k = rng.choice(list(live))
            ts = live[k]
            v = rng.randint(-5, 20)
            before = {(w, a.tag): ref.value(w, a)
                      for w in ex.open_windows for a in ex.aggs}
            try:
                batch = ex.update(k, ts, v)
            except LateDataError:
                pass
            else:
                ref.set(k, ts, v)
                assert_correction_batch(ex, ref, batch, before, "update", k)
        else:
            # append; some are late relative to the watermark
            ts = (next_ts if rng.random() < 0.45
                  else max(0, next_ts - rng.randint(1, 30)))
            next_ts = max(next_ts, ts + 1)
            k = rng.choice(keys)
            if k in live:
                continue
            v = rng.randint(-5, 20)
            try:
                ex.append(k, ts, v)
            except LateDataError:
                continue
            if (ref.watermark or 0) > ts:
                seen_late += 1
            ref.set(k, ts, v)
            live[k] = ts

        if rng.random() < 0.25:
            wm = (ref.watermark or 0) + rng.randint(0, 8)
            try:
                ex.advance_watermark(wm)
                ref.advance(wm)
            except ValueError:
                pass
        all_current(ex, ref)
    if seen_late == 0:
        pytest.skip("seed produced no late append")


def test_closed_windows_are_immutable_under_corrections():
    """After closing, every result must equal what the reference says, forever."""
    specs = [FixedWindows(10, name="f"), SlidingWindows(20, 10, name="s")]
    aggs = [Sum(), Min()]
    ex = Executor(specs, aggs)
    ref = Reference(specs, aggs)
    for i, ts in enumerate([1, 3, 8, 12, 18, 22]):
        ex.append(f"k{i}", ts, i)
        ref.set(f"k{i}", ts, i)
    ex.advance_watermark(10)
    # Results that were exposed before closing are the reference's final ones.
    frozen = {}
    for w in [Window(0, 10, "f"), Window(0, 20, "s"), Window(10, 20, "f")]:
        if ex.is_closed(w):
            assert latest_value(ex, w, aggs[0]) == ref.value(w, Sum())
            assert latest_value(ex, w, aggs[1]) == ref.value(w, Min())
            frozen[w] = ex.result(w, Sum())
    # k0 at ts=1: f[0,10) is closed, but s[0,20) is open until 20.  The
    # correction is admitted and the frozen window must not move.
    b = ex.update("k0", 1, 99)
    assert ex.result(Window(0, 10, "f"), Sum()) == frozen[Window(0, 10, "f")]
    assert Window(0, 10, "f") not in {r.window for r in b.results}
    # A correction touching only closed windows is refused outright.
    ex.advance_watermark(20)
    with pytest.raises(LateDataError):
        ex.update("k0", 1, 5)
    with pytest.raises(LateDataError):
        ex.retract("k0")
