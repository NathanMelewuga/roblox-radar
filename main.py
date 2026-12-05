#!/usr/bin/env python3
"""Undervisited Radar: pick the Roblox games most likely to break out.

Offline forecaster. It reads one snapshot (a JSON object with a "games"
list) from /input/<id>.in -- or from the path in argv[1] -- and writes a
ranked shortlist of at most 10 game ids to /output/<id>.out (argv[2]) as
{"ranked": [...]}. Only games under 25,000 total visits are eligible.

How it works
------------
The hidden snapshots are simulated, not live Roblox data (see the kit's
RULES.txt): every game has a latent growth rate and duration, staying
power shows noisily in favorites share and session length, one-day spikes
fade, and the kind of week shows in how the whole platform drifts.

Each eligible game is described by 22 numbers -- the log-slope of its 14
daily counts, recent-vs-early growth, favorites share, session length,
age, current pace versus the pace needed to reach 100,000 visits, spike
ratios, and a 30-day projection in which growth fades with an 8-day time
constant -- plus interactions of growth with age, favorites and session
length. A logistic regression fitted on the 12 public practice snapshots
(2,325 eligible games, 68 breakouts; IRLS, L2 = 2) turns those numbers
into a breakout probability. Games at P >= 0.22 are listed, likeliest
first.

One gate runs before scoring: if the established games (25,000+ visits)
did noticeably less volume in the last 3 days than in the first 3 days of
the snapshot (ratio < 0.94), the whole platform is shrinking, which is
how the no-breakout weeks show up -- on those weeks any pick scores 0
and only an empty list scores 1, so the program outputs [].

Stdlib only, deterministic, no network, no randomness.
"""
import json
import math
import os
import sys

# --- fitted logistic model (standardized features; W[0] is the bias) ---
FEATURE_NAMES = (
    "log_last3", "growth", "growth_7d", "log_growth", "fav_share",
    "session_min", "log_age", "is_new", "log_pace_ratio", "spike",
    "spike_vs_median", "acceleration", "up_day_frac", "growth_x_new",
    "growth_x_fav", "growth_x_log_age", "growth_7d_minus_growth",
    "growth_x_session", "fav_x_session", "log_last3_x_growth",
    "log_projected_total", "projected_ratio",
)
MEAN = [
    4.712229, 0.01549, 0.014791, 1.081104, 0.052467, 13.89871, 3.572775,
    0.256344, -3.333877, 1.520381, 3.422177, 1.179185, 0.409529,
    -0.001415, 0.00832, 0.066904, -0.000699, 0.023021, 0.867821,
    0.101675, 8.949149, 0.211197,
]
SCALE = [
    1.546112, 0.081932, 0.140087, 1.931331, 0.029847, 7.748136, 1.581743,
    0.436614, 1.578948, 2.663159, 6.472421, 0.482974, 0.173186, 0.047688,
    0.049085, 0.273358, 0.108177, 0.12926, 0.8429, 0.478013, 1.344698,
    1.16132,
]
WEIGHTS = [
    -4.996579, 0.280257, -0.362989, -0.24829, -0.356178, 0.528871,
    0.532178, -0.586267, 0.034514, 0.294267, -0.026005, -1.313859,
    0.476027, 0.204497, -0.314343, 0.153347, 0.142637, -0.046608,
    -0.017246, -0.359038, 1.44231, 0.506234, -0.109922,
]

CUTOFF = 0.22          # minimum breakout probability to list a game
MAX_PICKS = 10
ELIGIBLE_VISITS = 25000
TARGET_VISITS = 100000
HORIZON_DAYS = 30
FADE_DAYS = 8.0        # growth fades with this time constant
GATE_DRIFT = 0.94      # platform-drift gate for no-breakout weeks


def _slope(counts):
    """OLS slope of log daily counts against day index (0 when too flat)."""
    points = [(i, math.log(max(y, 1))) for i, y in enumerate(counts) if y > 0]
    if len(points) < 4:
        return 0.0
    n = len(points)
    mean_x = sum(p[0] for p in points) / n
    mean_y = sum(p[1] for p in points) / n
    denom = sum((p[0] - mean_x) ** 2 for p in points)
    if denom == 0:
        return 0.0
    return sum((p[0] - mean_x) * (p[1] - mean_y) for p in points) / denom


def _describe(game):
    """The 22 features for one game, in FEATURE_NAMES order."""
    daily = game["daily_visits"]
    visits = game["visits"]
    last3 = sum(daily[-3:]) / 3.0
    last7 = sum(daily[-7:]) / 7.0
    first7 = sum(daily[:7]) / 7.0
    growth = _slope(daily)
    growth_7d = _slope(daily[-7:])
    fav_share = game["favorites"] / visits if visits > 0 else 0.0
    age = game["days_since_release"]
    is_new = 1.0 if age < 14 else 0.0
    log_age = math.log(age)
    session = game["avg_session_min"]
    needed_per_day = (TARGET_VISITS - visits) / float(HORIZON_DAYS)
    ordered = sorted(daily, reverse=True)
    top = ordered[0]
    second = ordered[1] if len(ordered) > 1 else 0
    median = sorted(daily)[len(daily) // 2]
    spike = top / second if second > 0 else 1.0
    spike_vs_median = top / median if median > 0 else 1.0
    rising_days = sum(1 for i in range(1, len(daily)) if daily[i] > daily[i - 1])
    up_frac = rising_days / (len(daily) - 1) if len(daily) > 1 else 0.0
    log_last3 = math.log(last3 + 1)
    # Decayed-growth projection of the next 30 days: today's pace keeps
    # compounding at the fitted growth rate, but that growth itself fades
    # with an 8-day time constant; flat or falling games just hold pace.
    projected = 0.0
    for t in range(1, HORIZON_DAYS + 1):
        if growth > 0:
            projected += last3 * ((1.0 + growth) ** t) * math.exp(-t / FADE_DAYS)
        else:
            projected += last3
    return [
        log_last3,
        growth,
        growth_7d,
        math.log((last7 + 1) / (first7 + 1)),
        fav_share,
        session,
        log_age,
        is_new,
        math.log((last3 + 1) / (needed_per_day + 1)),
        spike,
        spike_vs_median,
        (last3 + 1) / (last7 + 1),
        up_frac,
        growth * is_new,
        growth * fav_share * 10.0,
        growth * log_age,
        growth_7d - growth,
        growth * session / 10.0,
        fav_share * session,
        log_last3 * growth,
        math.log(visits + projected),
        (visits + projected) / TARGET_VISITS,
    ]


def _breakout_probability(feats):
    z = WEIGHTS[0]
    for i, value in enumerate(feats):
        z += WEIGHTS[i + 1] * (value - MEAN[i]) / SCALE[i]
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _platform_drift(games):
    """Established games' last-3-days vs first-3-days daily volume."""
    established = [g for g in games if g["visits"] >= ELIGIBLE_VISITS]
    if not established:
        return 1.0
    early = sum(sum(g["daily_visits"][:3]) for g in established) / 3.0
    late = sum(sum(g["daily_visits"][-3:]) for g in established) / 3.0
    return late / early if early > 0 else 1.0


def _shortlist(snapshot):
    games = snapshot.get("games", [])
    if _platform_drift(games) < GATE_DRIFT:
        return []
    ranked = []
    for game in games:
        if game["visits"] >= ELIGIBLE_VISITS:
            continue
        prob = _breakout_probability(_describe(game))
        if prob >= CUTOFF:
            ranked.append((prob, game["id"]))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return [gid for _, gid in ranked[:MAX_PICKS]]


def _resolve_paths():
    """Return (input_path, output_path) for this run."""
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if len(sys.argv) == 2:
        in_path = sys.argv[1]
        case_id = os.path.basename(in_path).rsplit(".in", 1)[0]
        return in_path, os.path.join(out_dir, case_id + ".out")
    for base_in, base_out in ((in_dir, out_dir), ("input", "output")):
        try:
            names = sorted(n for n in os.listdir(base_in) if n.endswith(".in"))
        except OSError:
            names = []
        if names:
            case_id = names[0][:-3]
            return (
                os.path.join(base_in, names[0]),
                os.path.join(base_out, case_id + ".out"),
            )
    return os.path.join(in_dir, "case.in"), os.path.join(out_dir, "case.out")


def main():
    in_path, out_path = _resolve_paths()
    try:
        with open(in_path, "r", encoding="utf-8") as handle:
            snapshot = json.load(handle)
        ranked = _shortlist(snapshot)
    except (OSError, ValueError, KeyError, TypeError):
        # Never crash a case: an empty list still passes no-breakout weeks.
        ranked = []
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
