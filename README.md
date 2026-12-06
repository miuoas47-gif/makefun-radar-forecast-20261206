# Undervisited Radar — Roblox Breakout Forecaster

![make.fun bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)
![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/miuoas47-gif/makefun-radar-forecast-20261206/rank.svg)
![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/miuoas47-gif/makefun-radar-forecast-20261206/reward.svg)

Entry for make.fun's **Undervisited Radar: Rank the Next Roblox Breakout**
($500 USDC) bounty: an offline program that reads one snapshot of Roblox
game records and writes a ranked shortlist of the under-25,000-visit games
most likely to pass 100,000 visits within the next 30 days.

## How it runs

```sh
python3 main.py
```

For each test the entry reads the snapshot from `/input/<id>.in` and writes
its answer to `/output/<id>.out` — it never uses stdin or stdout. It runs
with no arguments, exits 0, is deterministic (no randomness, ties broken
by game id), and finishes each snapshot in well under the 2-second cap.
Only the Python standard library is used.

## The model

A logistic-regression ranker fitted on the 12 public practice snapshots
that ship with the competition kit. Each eligible game is scored from:

- **Level** — its fitted daily-visit level on the last day (log-linear fit
  over its 14 daily counts).
- **Recent growth** — the log-linear slope over the last 7 days, plus the
  full-period slope and their difference (acceleration).
- **Staying power** — its share of visits that became favourites, and its
  average session length (with a peak around 15 minutes).
- **Headroom** — how far its current level is from the daily rate it would
  need to reach 100,000 visits in 30 days.
- **Spike check** — games whose last 3 days sit far above their fitted
  level are one-day spikes that fade; in the practice data none of them
  broke out, so they are penalised hard.
- **New launches** — a game only a few days old is scored from its opening
  day instead of a slope, and its probability is capped at 0.10: launches
  are noisy, and even the strongest-looking launch broke out only about
  one time in eight in the practice data.

Two week-level decisions use the whole snapshot:

- **Empty-week gate.** When the platform's total daily visits in the
  second half of the window are barely above the first half (ratio under
  1.075), the week behaves like the practice weeks where nothing broke out
  at all, so the answer is the empty list — any pick in such a week scores
  0, while an empty list scores 1.
- **List length.** Otherwise the list adapts to how many breakouts the
  model expects in total: 4, 6, 8 or 10 picks. Shorter lists win in quiet
  weeks because every extra pick dilutes the score; longer lists win in
  viral weeks where more than ten games break out.

## Practice results

Tested against all 12 public practice snapshots plus the brief's example,
scored with the kit's own checker (`examples/reference/checker`):

| case | breakouts | score | bar 0.4 |
|------|-----------|-------|---------|
| ex1  | 1         | 1.00  | pass    |
| p01  | 2         | 0.25  | —       |
| p02  | 2         | 0.39  | —       |
| p03  | 3         | 0.44  | pass    |
| p04  | 5         | 0.62  | pass    |
| p05  | 4         | 0.45  | pass    |
| p06  | 7         | 0.53  | pass    |
| p07  | 15        | 0.50  | pass    |
| p08  | 14        | 0.86  | pass    |
| p09  | 16        | 0.71  | pass    |
| p10  | 0         | 1.00  | pass    |
| p11  | 0         | 1.00  | pass    |
| p12  | 0         | 1.00  | pass    |

11 of 13 pass at the 0.4 dev bar, 13 of 13 at 0.2, 7 of 13 at 0.6.
Leave-one-snapshot-out cross-validation of the same model and policy
gives 11/12 practice snapshots at 0.4, so the result is not an artefact
of fitting on the test snapshots. The two misses are quiet weeks where
one breakout was a new launch with a falling opening trend and the other
was a game flat at the snapshot — both patterns the practice data shows
are close to unpredictable.

## Files

- `main.py` — the whole entry: feature extraction, fitted weights, the
  empty-week gate and the adaptive list length.
- `README.md` — this file.
- `LICENSE` — MIT.
