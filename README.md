# Undervisited Radar

[![make.fun · Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/NathanMelewuga/roblox-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/NathanMelewuga/roblox-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

**Spot the next Roblox breakout while it is still under 25,000 visits.**

An offline forecaster: it reads one snapshot of Roblox game records
(`/input/<id>.in`, or a path passed as argv[1]) and writes a ranked
shortlist of at most 10 game ids to `/output/<id>.out` (or argv[2]) as
`{"ranked": [...]}`.

## How it works

A logistic model, fitted on the 12 public practice snapshots, scores every
eligible game (< 25,000 visits) from its 14 days of daily visits:

- **Growth**: log-slope of daily visits over 14 days and over the last
  7 days, recent-vs-early growth, and the share of rising days.
- **Staying power**: favorites share and average session length — the
  signals the simulation says separate games that keep growing from
  one-day spikes that fade.
- **Headroom**: current daily pace vs the pace needed to reach 100,000
  visits in 30 days, plus a decayed-growth projection of the next 30 days
  (growth fades with an 8-day time constant).
- **Age**: new launches ramp differently from older games, so growth is
  interacted with age, favorites and session length.

Games with breakout probability ≥ 0.18 are listed, likeliest first.
A platform-drift gate watches the established games (25k+ visits): when
their volume is shrinking, the whole platform is in a no-breakout week,
so the program outputs an empty list — on those weeks any pick scores 0
and only the empty list scores 1.

## Results on the public examples

12 of 13 pass (kit checker, bar 0.4): ex1 scores 1.0; all three
no-breakout weeks score 1.0 (empty list); quiet/normal/viral weeks score
0.48–0.94. The one miss is p01 (0.23), a quiet week whose two breakouts
include a 3-day-old game whose last days were falling. Leave-one-week-out
validation of the same model: 10–11 of 12 practice cases pass at bar 0.4.

Runs in ~0.1 s per case (cap 2 s), stdlib only, fully deterministic —
two runs write byte-identical output.
