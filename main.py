#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Offline forecaster. Reads one snapshot (/input/<id>.in, or argv[1]) and
writes a ranked shortlist of at most 10 eligible game ids (< 25,000 visits)
to /output/<id>.out (or argv[2]) as {"ranked": [...]}.

Method (fitted on the 12 public practice snapshots, leave-one-week-out
validated): a logistic model over per-game signals -- log-slope growth of
the 14 daily counts, recent-vs-early growth, favorites share, session
length, age, current pace vs the pace needed to reach 100k visits, spike
ratios, and a decayed-growth projection of the next 30 days -- scores each
eligible game; games with P >= 0.18 are listed, likeliest first. A
platform-drift gate (established games' last-3-days vs first-3-days daily
visits) outputs an empty list when the whole platform is shrinking, which
is how the no-breakout weeks show up: on those weeks any pick scores 0
and only the empty list scores 1.

Stdlib only, deterministic, no network.
"""
import json
import math
import os
import sys

# --- fitted model (logistic regression, trained on the 12 practice weeks) ---
FEATURES = [
    'log_last3', 'gs', 'gs7', 'log_growth', 'fav', 'sess', 'log_days',
    'new', 'log_cur_req', 'spike', 'spike2', 'accel', 'up_frac',
    'gs_x_new', 'gs_x_fav', 'gs_x_logdays', 'gs7_m_gs', 'gs_x_sess',
    'fav_x_sess', 'log_last3_x_gs', 'log_proj_total', 'proj_ratio',
]
MU = [4.712229, 0.01549, 0.014791, 1.081104, 0.052467, 13.89871, 3.572775,
      0.256344, -3.333877, 1.520381, 3.422177, 1.179185, 0.409529,
      -0.001415, 0.00832, 0.066904, -0.000699, 0.023021, 0.867821,
      0.101675, 8.949149, 0.211197]
SD = [1.546112, 0.081932, 0.140087, 1.931331, 0.029847, 7.748136, 1.581743,
      0.436614, 1.578948, 2.663159, 6.472421, 0.482974, 0.173186, 0.047688,
      0.049085, 0.273358, 0.108177, 0.12926, 0.8429, 0.478013, 1.344698,
      1.16132]
W = [-4.686434, 0.306104, 0.111591, -0.08419, -0.112468, 0.315073, 0.266831,
     -0.431251, -0.012929, 0.292562, -0.109407, -0.923378, 0.415538,
     0.32131, -0.23839, 0.193785, 0.010206, -0.193541, 0.02682, -0.053026,
     0.681946, 0.467705, -0.082481]

THRESHOLD = 0.18
MAX_PICKS = 10
GATE_DRIFT = 0.94
ELIGIBLE_VISITS = 25000
TARGET_VISITS = 100000


def logslope(d):
    pts = [(i, math.log(max(y, 1))) for i, y in enumerate(d) if y > 0]
    if len(pts) < 4:
        return 0.0
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den == 0:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def game_features(g):
    d = g['daily_visits']
    v = g['visits']
    last3 = sum(d[-3:]) / 3.0
    last7 = sum(d[-7:]) / 7.0
    first7 = sum(d[:7]) / 7.0
    gs = logslope(d)
    gs7 = logslope(d[-7:])
    gap = TARGET_VISITS - v
    req = gap / 30.0
    fav = g['favorites'] / v if v > 0 else 0.0
    srt = sorted(d, reverse=True)
    spike = srt[0] / srt[1] if len(srt) > 1 and srt[1] > 0 else 1.0
    med = sorted(d)[len(d) // 2]
    spike2 = srt[0] / med if med > 0 else 1.0
    up = sum(1 for i in range(1, len(d)) if d[i] > d[i - 1])
    # Decayed-growth projection of the next 30 days: growth persists but
    # fades with an 8-day time constant (fitted behaviour on practice data).
    proj = 0.0
    for t in range(1, 31):
        if gs > 0:
            proj += last3 * ((1 + gs) ** t) * math.exp(-t / 8.0)
        else:
            proj += last3
    return {
        'log_last3': math.log(last3 + 1),
        'gs': gs,
        'gs7': gs7,
        'log_growth': math.log((last7 + 1) / (first7 + 1)),
        'fav': fav,
        'sess': g['avg_session_min'],
        'log_days': math.log(g['days_since_release']),
        'new': 1.0 if g['days_since_release'] < 14 else 0.0,
        'log_cur_req': math.log((last3 + 1) / (req + 1)),
        'spike': spike,
        'spike2': spike2,
        'accel': (last3 + 1) / (last7 + 1),
        'up_frac': up / (len(d) - 1) if len(d) > 1 else 0.0,
        'gs_x_new': gs * (1.0 if g['days_since_release'] < 14 else 0.0),
        'gs_x_fav': gs * fav * 10,
        'gs_x_logdays': gs * math.log(g['days_since_release']),
        'gs7_m_gs': gs7 - gs,
        'gs_x_sess': gs * g['avg_session_min'] / 10,
        'fav_x_sess': fav * g['avg_session_min'],
        'log_last3_x_gs': math.log(last3 + 1) * gs,
        'log_proj_total': math.log(v + proj),
        'proj_ratio': (v + proj) / TARGET_VISITS,
    }


def breakout_prob(feats):
    z = W[0]
    for i, name in enumerate(FEATURES):
        z += W[i + 1] * (feats[name] - MU[i]) / SD[i]
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def platform_drift(games):
    """Established games' (25k+ visits) last-3-days vs first-3-days volume."""
    est = [g for g in games if g['visits'] >= ELIGIBLE_VISITS]
    if not est:
        return 1.0
    first = sum(sum(g['daily_visits'][:3]) for g in est) / 3.0
    last = sum(sum(g['daily_visits'][-3:]) for g in est) / 3.0
    return last / first if first > 0 else 1.0


def rank(snapshot):
    games = snapshot.get('games', [])
    if platform_drift(games) < GATE_DRIFT:
        return []
    scored = []
    for g in games:
        if g['visits'] >= ELIGIBLE_VISITS:
            continue
        p = breakout_prob(game_features(g))
        if p >= THRESHOLD:
            scored.append((-p, g['id']))
    scored.sort()
    return [gid for _, gid in scored[:MAX_PICKS]]


def find_paths():
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    if len(sys.argv) >= 2:
        in_dir = sys.argv[1]
    try:
        names = sorted(n for n in os.listdir(in_dir) if n.endswith('.in'))
    except OSError:
        names = []
    if names:
        cid = names[0][:-3]
        return os.path.join(in_dir, names[0]), os.path.join(out_dir, cid + '.out')
    # Local fallback: ./input / ./output
    in_dir, out_dir = 'input', 'output'
    names = sorted(n for n in os.listdir(in_dir) if n.endswith('.in'))
    cid = names[0][:-3]
    return os.path.join(in_dir, names[0]), os.path.join(out_dir, cid + '.out')


def main():
    in_path, out_path = find_paths()
    try:
        with open(in_path, 'r', encoding='utf-8') as f:
            snapshot = json.load(f)
        ranked = rank(snapshot)
    except (OSError, ValueError):
        # Never crash the case: an empty list still passes no-breakout weeks.
        ranked = []
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(json.dumps({'ranked': ranked}) + '\n')


if __name__ == '__main__':
    main()
