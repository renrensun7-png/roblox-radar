#!/usr/bin/env python3
# SPDX-License-Identifier: 0BSD
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot (JSON) and writes a ranked list of at most 10 eligible
game ids most likely to pass 100,000 visits within 30 days.

Method: logistic-regression ranker fitted on the 12 public practice
snapshots (leave-one-case-out total DCG 8.22/12, 10 of 12 cases at or above
the 0.4 bar; in-sample 8.75/12, 11 of 12). Features are robust growth
statistics of each game's 14-day history (Theil-Sen log-trend, trimmed
recent level, spike/noise penalties, favorites*session staying power) plus
the platform drift (median 7-day growth of established games), which
separates viral/normal/quiet weeks from weeks where nothing breaks out.

Policy (tuned on the practice set):
  drift < 0.90 -> only a very confident pick (p >= 0.45, at most 3);
  otherwise    -> every pick with p >= 0.20, at most 10, best first.
  If nothing qualifies, the answer is the empty list.

Pure standard library, deterministic: no randomness, ties broken by id,
so two runs write identical bytes.
"""
import glob
import json
import math
import os
import statistics
import sys

# --- fitted logistic regression (extra features, L2=0.0005, all 12 cases) ---
W = [-5.319508, 1.179965, 0.093710, -0.335247, 0.137490, -0.485557,
     0.608142, -0.120294, -0.206669, 0.156739, -0.075009, 0.398956,
     -0.321453, -0.903443, 1.078641, 0.278275, -0.434839, -1.156320,
     -0.328899, 1.638332]
MU = [4.681772, 4.053651, 0.884329, 1.089474, 0.255103, 0.000177,
      1.049344, 2.779742, 3.572775, 11.446982, 0.677333, 0.166666,
      0.196289, -0.653843, 0.127312, 0.005913, -0.020659, 2.353294,
      0.02477]
SD = [1.589163, 1.953109, 1.469898, 1.701638, 1.583005, 1.309621,
      0.596939, 1.549627, 1.581743, 0.071477, 0.269529, 0.147865,
      0.216928, 1.128064, 0.333322, 0.393857, 1.170209, 0.62198,
      0.751777]

TAU = 0.20          # normal pick threshold
TAU_LOW_DRIFT = 0.45  # pick threshold when the platform looks dead
DRIFT_EMPTY = 0.90  # below this the week probably has no breakouts
MAX_PICKS = 10
MAX_PICKS_LOW_DRIFT = 3


def median(vals):
    return statistics.median(vals)


def theil_sen(xs, ys):
    """Median pairwise slope; robust to a single spike day."""
    slopes = []
    n = len(xs)
    for i in range(n):
        for j in range(i + 1, n):
            if xs[j] != xs[i]:
                slopes.append((ys[j] - ys[i]) / (xs[j] - xs[i]))
    if not slopes:
        return 0.0
    return float(median(slopes))


def ols_log_slope(d):
    """OLS slope (and residual sd) of log daily visits over the last 7
    nonzero days; x = 0..6 inside that window."""
    pts = [(i, math.log(v)) for i, v in enumerate(d[-7:]) if v > 0]
    if len(pts) < 3:
        return 0.0, 0.0
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    slope = (sum((x - mx) * (y - my) for x, y in pts) / den) if den else 0.0
    a = my - slope * mx
    resid = [y - (a + slope * x) for x, y in pts]
    rsd = math.sqrt(sum(r * r for r in resid) / len(resid))
    return slope, rsd


def features(g):
    d = g["daily_visits"]
    visits = g["visits"]
    fav_ratio = g["favorites"] / max(visits, 1)
    session = g["avg_session_min"]
    age = g["days_since_release"]

    last3 = sum(d[-3:]) / 3.0
    last7 = sum(d[-7:]) / 7.0
    first7 = sum(d[:7]) / 7.0
    first3 = sum(d[:3]) / 3.0
    med7 = median(d[-7:])
    mx = max(d)
    growth7 = last7 / max(first7, 1)
    growth3 = last3 / max(first3, 1)
    last_vs_max = d[-1] / max(mx, 1)

    ols_slope, resid_sd = ols_log_slope(d)
    r_ols = math.exp(ols_slope)

    # robust (Theil-Sen) slope on the last 7 nonzero days, x = day index
    nz = [(i, v) for i, v in enumerate(d) if v > 0]
    pts = [(i, math.log(v)) for i, v in nz[-7:]]
    if len(pts) >= 3:
        tslope = theil_sen([p[0] for p in pts], [p[1] for p in pts])
    else:
        tslope = 0.0

    # trimmed recent level: mean of last 5 days dropping the max (spike-proof)
    last5 = sorted(d[-5:])
    level = sum(last5[:-1]) / max(len(last5) - 1, 1)
    spike = max(d[-3:]) / max(level, 1)

    stay = fav_ratio * session
    young = 1.0 if age <= 4 else 0.0

    # acceleration: Theil-Sen slope of first 7 nonzero days vs last 7
    def ts(pts_):
        if len(pts_) < 3:
            return 0.0
        return theil_sen([p[0] for p in pts_], [math.log(p[1]) for p in pts_])
    accel = ts(nz[-7:]) - ts(nz[:7])

    n_hist = len(nz)
    log_last3 = math.log(max(last3, 1))
    x = [
        log_last3,
        math.log(max(med7, 1)),
        math.log(max(min(growth7, 50.0), 0.2)),
        math.log(max(min(growth3, 50.0), 0.2)),
        (r_ols - 1.0) * 10.0,
        tslope * 10.0,
        fav_ratio * 20.0,
        session / 5.0,
        math.log(max(age, 1)),
        math.log(max(100000 - visits, 1)),
        last_vs_max,
        min(spike, 10.0) / 10.0,
        resid_sd,
        math.log(max(stay, 0.01)),
        young,
        young * tslope * 10.0,
        accel * 10.0,
        math.log(max(n_hist, 1)),
        log_last3 * tslope,
    ]
    return x, growth7


def predict(x):
    z = W[0]
    for wi, xi, mui, sdi in zip(W[1:], x, MU, SD):
        z += wi * (xi - mui) / sdi
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z)) if z < 30 else 1.0
    ez = math.exp(z) if z > -30 else 0.0
    return ez / (1.0 + ez)


def find_io():
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    if len(sys.argv) == 2 and os.path.isfile(sys.argv[1]):
        stem = os.path.splitext(os.path.basename(sys.argv[1]))[0]
        return sys.argv[1], os.path.join("/output", stem + ".out")
    if len(sys.argv) == 2:
        cand = os.path.join("/input", sys.argv[1] + ".in")
        if os.path.isfile(cand):
            return cand, os.path.join("/output", sys.argv[1] + ".out")
    # the harness sets these (process driver; docker mounts /input, /output)
    env_in = os.environ.get("MAKEFUN_INPUT_DIR")
    env_out = os.environ.get("MAKEFUN_OUTPUT_DIR")
    if env_in:
        ins = sorted(glob.glob(os.path.join(env_in, "*.in")))
        if ins:
            stem = os.path.splitext(os.path.basename(ins[0]))[0]
            outdir = env_out or "/output"
            return ins[0], os.path.join(outdir, stem + ".out")
    for base in ("/input", "input"):
        ins = sorted(glob.glob(os.path.join(base, "*.in")))
        if len(ins) == 1:
            stem = os.path.splitext(os.path.basename(ins[0]))[0]
            outdir = "/output" if base == "/input" else "output"
            return ins[0], os.path.join(outdir, stem + ".out")
        if len(ins) > 1:
            ins.sort()
            stem = os.path.splitext(os.path.basename(ins[0]))[0]
            outdir = "/output" if base == "/input" else "output"
            return ins[0], os.path.join(outdir, stem + ".out")
    ins = sorted(glob.glob("*.in"))
    if ins:
        stem = os.path.splitext(os.path.basename(ins[0]))[0]
        return ins[0], stem + ".out"
    raise SystemExit("no input snapshot found")


def main():
    in_path, out_path = find_io()
    with open(in_path, "r", encoding="utf-8") as f:
        snap = json.load(f)
    games = snap["games"]

    scored = []
    inelig_growth = []
    for g in games:
        d = g["daily_visits"]
        last7 = sum(d[-7:]) / 7.0
        first7 = sum(d[:7]) / 7.0
        growth7 = last7 / max(first7, 1)
        if g["visits"] >= 25000:
            inelig_growth.append(growth7)
            continue
        x, _ = features(g)
        scored.append((predict(x), g["id"]))
    drift = median(inelig_growth) if inelig_growth else 1.0

    ranked = sorted(scored, key=lambda t: (-t[0], t[1]))
    if drift < DRIFT_EMPTY:
        picks = [gid for p, gid in ranked if p >= TAU_LOW_DRIFT][:MAX_PICKS_LOW_DRIFT]
    else:
        picks = [gid for p, gid in ranked if p >= TAU][:MAX_PICKS]

    outdir = os.path.dirname(out_path)
    if outdir:
        os.makedirs(outdir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": picks}))


if __name__ == "__main__":
    main()
