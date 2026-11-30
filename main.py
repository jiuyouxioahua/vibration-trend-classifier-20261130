#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} per .in file in
MAKEFUN_INPUT_DIR and writes {"label": ..., "onset_time": ...} per .out file
in MAKEFUN_OUTPUT_DIR, same stem. Python 3.13 standard library only.

Method (log space; changes here are multiplicative):
  1. Split off low inactive / floor readings with the largest gap in the
     sorted log values (guarded to the lower part of the distribution).
  2. Rules A / B on the active readings (isolated glitches during active
     periods still count as active timestamps).
  3. Baseline levels are tracked with the 75th percentile (upper envelope),
     so daily/weekly cycles and recurring low operating levels do not drag
     the baseline down. A two-line kink fit on smoothed binned upper
     quantiles finds the dominant departure; a first-sustained-exceedance
     scan around it pins the onset.
  4. Post-onset shape decides sustained_rise / step_stable /
     spike_recovery; confirmation counts decide whether the change counts,
     otherwise rule C (short tail elevation) means insufficient_data.
     A dedicated spike scan catches short elevations the binned kink fit
     smooths away.
"""

import json
import math
import os
import statistics

DEBUG = bool(os.environ.get("VIB_DEBUG"))


def log(*a):
    if DEBUG:
        print("[vib]", *a, flush=True)


def med(xs):
    return statistics.median(xs)


def quant(xs, p):
    """p-th quantile (linear interpolation), deterministic."""
    s = sorted(xs)
    n = len(s)
    if n == 1:
        return s[0]
    pos = p * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def q75(xs):
    """75th percentile (linear interpolation), deterministic."""
    return quant(xs, 0.75)


def wmedian(pairs):
    s = sorted(pairs)
    tot = sum(w for _, w in s)
    acc = 0.0
    for val, w in s:
        acc += w
        if acc >= tot / 2.0:
            return val
    return s[-1][0]


def ls_line(xs, ys):
    """Least squares y = a + b*x on raw points; None if degenerate."""
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 1e-12:
        return (my, 0.0)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx
    return (my - b * mx, b)


def sse_line(xs, ys, fit):
    a, b = fit
    return sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))


# ---------------------------------------------------------------- inactive


def active_mask(y):
    """True for readings at the operating level; False for low floor /
    inactive readings. Uses the largest gap in sorted log values whose
    upper edge sits below the 80th percentile (so a high spike cluster is
    never split off). Returns (mask, threshold or None)."""
    n = len(y)
    if n < 4:
        return [True] * n, None
    ys = sorted(y)
    p80 = ys[min(n - 1, int(0.80 * n))]
    best_gap = 0.8
    best_i = -1
    for i in range(n - 1):
        if ys[i + 1] > p80:
            break
        g = ys[i + 1] - ys[i]
        if g > best_gap:
            best_gap = g
            best_i = i
    if best_i < 0:
        return [True] * n, None
    thr = (ys[best_i] + ys[best_i + 1]) / 2.0
    return [v >= thr for v in y], thr


def count_active_times(t, active):
    """Active timestamps for rules A/B: gap-method actives plus isolated
    low readings flanked by actives (glitches during active periods)."""
    n = len(t)
    times = [t[i] for i in range(n) if active[i]]
    have = set(times)
    for i in range(n):
        if active[i]:
            continue
        if i == 0 or i == n - 1:
            continue
        if active[i - 1] and active[i + 1]:
            if t[i] - t[i - 1] <= 7.0 and t[i + 1] - t[i] <= 7.0:
                if t[i] not in have:
                    times.append(t[i])
                    have.add(t[i])
    times.sort()
    return times


# ------------------------------------------------------------------- kink


def kink_fit(bt, bl):
    """Best two-line split of binned (time, upper-quantile level).
    Returns (k, improvement, sse_single_line) with k = last pre bin,
    or None."""
    B = len(bt)
    if B < 6:
        return None
    single = ls_line(bt, bl)
    if single is None:
        return None
    sse0 = sse_line(bt, bl, single)
    if sse0 <= 1e-12:
        return None
    best = None
    for k in range(2, B - 3):
        pre_fit = ls_line(bt[: k + 1], bl[: k + 1])
        post_fit = ls_line(bt[k + 1:], bl[k + 1:])
        if pre_fit is None or post_fit is None:
            continue
        sse = (sse_line(bt[: k + 1], bl[: k + 1], pre_fit)
               + sse_line(bt[k + 1:], bl[k + 1:], post_fit))
        imp = sse0 - sse
        if best is None or imp > best[1]:
            best = (k, imp, sse0)
    return best


def refine_onset(ta, ya, boundary_t, first_level):
    """First sustained exceedance around the coarse kink boundary.
    Baseline = 75th percentile of readings 30..5 days before the boundary
    (the level just before the change); if that window sits far above the
    series' first-fifth level the kink is late and the first-fifth level
    is used instead. A reading counts when it exceeds baseline + 0.15 log
    and the median of the next 5 readings does too. A short episode that
    falls back to baseline within 10 days is a noise cluster / restart
    transient: veto it and keep scanning. An episode of 6+ elevated
    readings accepts at once. Two passes: +-30 days, then +-75 days.
    Returns (split_index j, onset_time) or None."""
    m = len(ta)
    pre_win = [ya[i] for i in range(m)
               if boundary_t - 30.0 <= ta[i] <= boundary_t - 5.0]
    if len(pre_win) >= 5:
        level0 = q75(pre_win)
    else:
        pre_all = [ya[i] for i in range(m) if ta[i] < boundary_t]
        if len(pre_all) < 3:
            return None
        level0 = q75(pre_all)
    if level0 > first_level + 0.45:
        level0 = first_level
    thr = level0 + 0.15
    for lo_t, hi_t in ((boundary_t - 30.0, boundary_t + 30.0),
                       (boundary_t - 75.0, boundary_t + 75.0)):
        j = 0
        while j < m and ta[j] < lo_t:
            j += 1
        while j < m and ta[j] <= hi_t:
            if ya[j] > thr:
                nxt = ya[j + 1: j + 6]
                if len(nxt) >= 3 and med(nxt) > thr:
                    # Episode: extend while above thr, tolerating up to
                    # 2 consecutive dips (cycle troughs / noise).
                    cnt = 1
                    last = j
                    dips = 0
                    k = j + 1
                    while k < m:
                        if ya[k] > thr:
                            cnt += 1
                            last = k
                            dips = 0
                        else:
                            dips += 1
                            if dips > 2:
                                break
                        k += 1
                    if cnt >= 6:
                        return j, (ta[j - 1] + ta[j]) / 2.0
                    # Short episode: veto if it falls back to baseline.
                    end_t = ta[last]
                    fut = [ya[i] for i in range(last + 1, m)
                           if ta[i] <= end_t + 10.0]
                    if len(fut) < 3:
                        fut = ya[last + 1: last + 6]
                    if len(fut) >= 3 and med(fut) < thr:
                        j = last + 1
                        continue
                    return j, (ta[j - 1] + ta[j]) / 2.0
            j += 1
    return None


# ------------------------------------------------------------------ solve


def spike_scan(ta, ya):
    """Dedicated spike detector for elevations too short to move the binned
    kink fit (a 1-bin spike is smoothed away there). Finds a bounded
    episode of >=3 readings spanning >=1.5 days, peaking >=0.35 log above
    the earlier baseline, with a median above it too, that recovers
    toward the baseline afterwards. A gradually decaying episode (restart
    transient) or one right after a restart gap with a modest peak is not
    a spike. Returns (split_index j, onset_time) or None."""
    m = len(ta)
    i = 0
    while i < m:
        pre = ya[:i]
        if len(pre) >= 10 and ta[i - 1] - ta[0] >= 10.0:
            l0 = q75(pre)
            if ya[i] > l0 + 0.30:
                cnt = 1
                last = i
                dips = 0
                peak = ya[i]
                k = i + 1
                while k < m:
                    if ya[k] > l0 + 0.30:
                        cnt += 1
                        last = k
                        dips = 0
                        peak = max(peak, ya[k])
                    else:
                        dips += 1
                        if dips > 2:
                            break
                    k += 1
                span = ta[last] - ta[i]
                ep = [ya[x] for x in range(i, last + 1) if ya[x] > l0 + 0.30]
                if (cnt >= 3 and span >= 1.5 and peak - l0 >= 0.35
                        and len(ep) >= 3 and med(ep) - l0 >= 0.30):
                    post = ya[last + 1:]
                    if len(post) >= 7 and ta[-1] - ta[i] >= 14.0:
                        post_level = q75(post[-10:]) if len(post) >= 10 else q75(post)
                        near = [ya[x] for x in range(last + 1, m)
                                if ta[x] <= ta[last] + 14.0]
                        near_level = q75(near) if len(near) >= 3 else post_level
                        # Decaying episode = restart transient, not a spike.
                        half = len(ep) // 2
                        decaying = (len(ep) >= 4 and half > 0
                                    and med(ep[:half]) - med(ep[half:]) >= 0.15)
                        # Modest peak right after a restart gap = transient.
                        gap_before = ta[i] - (ta[i - 1] if i > 0 else ta[i])
                        restart = gap_before > 7.0 and peak - l0 < 0.60
                        if (abs(post_level - l0) <= 0.40
                                and abs(near_level - l0) <= 0.45
                                and not decaying and not restart):
                            log("spike_scan hit i=%d onset~%.2f peak=%.3f l0=%.3f"
                                % (i, (ta[i - 1] + ta[i]) / 2.0, peak, l0))
                            return i, (ta[i - 1] + ta[i]) / 2.0
                i = last + 1
                continue
        i += 1
    return None


def solve_one(ts, vs):
    pairs = sorted(zip(ts, vs))
    t = [p[0] for p in pairs]
    v = [p[1] for p in pairs]
    n = len(t)
    if n == 0:
        return ("insufficient_data", None)
    y = [math.log(x) for x in v]

    active, thr = active_mask(y)
    act_times = count_active_times(t, active)
    log("n=%d thr=%s n_active_times=%d" % (n, thr, len(act_times)))
    # Rule A: fewer than 15 active readings.
    if len(act_times) < 15:
        return ("insufficient_data", None)
    # Rule B: active span under 14 days.
    if act_times[-1] - act_times[0] < 14.0:
        return ("insufficient_data", None)

    ai = [i for i in range(n) if active[i]]
    ta = [t[i] for i in ai]
    ya = [y[i] for i in ai]
    m = len(ta)
    if m < 15 or ta[-1] - ta[0] < 14.0:
        return ("insufficient_data", None)

    # ---- binned upper-quantile levels, 3-bin median smoothed
    B = min(25, max(8, m // 4))
    bt, bl = [], []
    for b in range(B):
        lo = b * m // B
        hi = (b + 1) * m // B
        if hi <= lo:
            continue
        bt.append(med(ta[lo:hi]))
        bl.append(q75(ya[lo:hi]))
    NB = len(bl)
    bls = []
    for i in range(NB):
        w = bl[max(0, i - 1): min(NB, i + 2)]
        bls.append(med(w))

    kink = kink_fit(bt, bls)
    # Early level: 25th percentile of the first 5 bins, so a brief
    # restart transient sitting in an early bin cannot inflate it.
    early_level = quant(bls[:5], 0.25)
    max_dep = max(bls) - early_level
    end_level = med(bls[-3:])
    end_dep = end_level - early_level
    log("bins=%d early=%.3f max_dep=%.3f end_dep=%.3f kink=%s"
        % (NB, early_level, max_dep, end_dep,
           None if kink is None else (kink[0], round(kink[1], 3), round(kink[2], 3))))
    material = (max_dep >= 0.25) or (end_dep >= 0.15)
    cand = None  # (split_index j, onset_time, pre_level)
    if kink is not None and material and kink[1] > 0.25 * kink[2]:
        k = kink[0]
        j0 = (k + 1) * m // B
        j0 = max(1, min(m - 1, j0))
        boundary_t = (ta[j0 - 1] + ta[j0]) / 2.0
        got = refine_onset(ta, ya, boundary_t, q75(ya[:max(3, m // 5)]))
        if got is not None:
            j, onset = got
            pre_level = q75(ya[:j])
            cand = (j, onset, pre_level)
            log("kink bin=%d boundary=%.2f j=%d onset=%.3f pre=%.3f"
                % (k, boundary_t, j, onset, pre_level))
        else:
            log("kink bin=%d boundary=%.2f: no sustained exceedance found"
                % (k, boundary_t))

    if cand is not None:
        j, onset, pre_level = cand
        post = ya[j:]
        pre_count = j
        pre_span = (ta[j - 1] - ta[0]) if j > 0 else 0.0
        post_count = len(post)
        post_span = (ta[-1] - ta[j]) if post_count else 0.0
        log("confirm pre=%d/%.1fd post=%d/%.1fd"
            % (pre_count, pre_span, post_count, post_span))
        confirmed = (pre_count >= 6 and pre_span >= 10.0
                     and post_count >= 7 and post_span >= 14.0)
        if confirmed:
            label = classify_shape(pre_level, post, ta, j)
            log("label=%s" % label)
            return (label, round(onset, 4))
        # Not confirmed: a short spike may have been smoothed away by the
        # binned kink fit; check for one before ruling on the tail.
        sp = spike_scan(ta, ya)
        if sp is not None:
            return ("spike_recovery", round(sp[1], 4))
        # Not confirmed: maybe rule C tail elevation.
        if rule_c(ta, ya, t, active):
            return ("insufficient_data", None)
        # Ambiguous zone (6 post readings / 7-14d span): best guess is the
        # change the data shows.
        if post_count >= 6 and post_span >= 7.0:
            label = classify_shape(pre_level, post, ta, j)
            return (label, round(onset, 4))
        if post_count >= 2:
            return ("insufficient_data", None)
        return ("no_change", None)

    # No confirmed change: short-spike scan, then rule C tail check, else
    # no change.
    sp = spike_scan(ta, ya)
    if sp is not None:
        return ("spike_recovery", round(sp[1], 4))
    if rule_c(ta, ya, t, active):
        return ("insufficient_data", None)
    return ("no_change", None)


def classify_shape(pre_level, post, ta, j):
    """post: log values at/after onset; ta/j locate them in time.
    Levels use the 75th percentile so cycles do not drag them down."""
    np_ = len(post)
    early = q75(post[:7])
    late = q75(post[-7:])
    t0 = ta[j]
    t1 = ta[-1]
    mid_vals = [post[i] for i in range(np_)
                if t0 + (t1 - t0) / 3.0 <= ta[j + i] <= t0 + 2.0 * (t1 - t0) / 3.0]
    mid = q75(mid_vals) if len(mid_vals) >= 3 else None
    log("shape pre=%.3f early=%.3f mid=%s late=%.3f"
        % (pre_level, early, None if mid is None else round(mid, 3), late))
    # Still rising at the end -> sustained rise.
    if mid is not None and late - mid >= 0.15:
        return "sustained_rise"
    if late - early >= 0.30 and late - pre_level >= 0.35:
        return "sustained_rise"
    # Bounded elevation that falls back toward the earlier baseline.
    if early - pre_level >= 0.30:
        ratio = (late - pre_level) / (early - pre_level)
        if ratio < 0.6 and (early - late) >= 0.20:
            return "spike_recovery"
    return "step_stable"


def rule_c(ta, ya, t, active):
    """Rule C: a clear upward departure only at the very end, 2-5 elevated
    active readings, and the bracket midpoint under 7 days before the last
    active reading. Excludes restart transients, returns to an earlier high
    regime, and lone glitches."""
    m = len(ta)
    if m < 12:
        return False
    # Full active timestamps (glitches kept) for the time calculation.
    full_times = count_active_times(t, active)
    last_t = full_times[-1]
    for k in range(2, 6):
        if m - k < 10:
            continue
        tail = ya[m - k:]
        pre = ya[:m - k]
        l0 = q75(pre)
        if q75(tail) - l0 < 0.25:
            continue
        if med(tail) - l0 < 0.10:
            continue  # not a clear departure (some tail readings at baseline)
        t_first_tail = ta[m - k]
        # last pre-departure active timestamp (full set, glitches kept)
        pre_times = [x for x in full_times if x < t_first_tail]
        if not pre_times:
            continue
        t_pre_last = pre_times[-1]
        midpt = (t_pre_last + t_first_tail) / 2.0
        if last_t - midpt >= 7.0:
            continue
        # Exclude a return to an earlier high regime.
        earlier_high = max(q75(pre[i:i + 5]) for i in range(0, max(1, len(pre) - 4)))
        if abs(q75(tail) - earlier_high) < 0.15 and earlier_high - l0 >= 0.25:
            log("rule C skipped: return to earlier high regime")
            continue
        # Exclude a restart transient: tail decays back toward baseline.
        if tail[-1] - l0 < 0.15 and tail[0] - tail[-1] >= 0.15:
            log("rule C skipped: decaying tail (restart transient)")
            continue
        log("rule C hit k=%d tail_q75=%.3f l0=%.3f last-mid=%.2f"
            % (k, q75(tail), l0, last_t - midpt))
        return True
    return False


def main():
    try:
        os.umask(0o022)
    except Exception:
        pass
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        os.makedirs(out_dir, exist_ok=True)
    except Exception:
        pass
    try:
        names = sorted(os.listdir(in_dir))
    except Exception:
        names = []
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, stem + ".out")
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            label, onset = solve_one(data["timestamps"], data["values"])
        except Exception as exc:  # never lose the whole run on one case
            log("error on %s: %r" % (name, exc))
            label, onset = "insufficient_data", None
        text = json.dumps({"label": label, "onset_time": onset},
                          separators=(",", ":")) + "\n"
        with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        try:
            os.chmod(out_path, 0o644)
        except Exception:
            pass


if __name__ == "__main__":
    main()
