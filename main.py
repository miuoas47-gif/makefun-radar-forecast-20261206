#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in and writes {"ranked": [ids...]} to /output/<id>.out.

A game is eligible when its total visits are under 25,000. It breaks out
when its visits plus the next 30 days reach 100,000. The ranker below is a
logistic model fitted on the 12 public practice snapshots: it scores each
eligible game from its fitted daily-visit level, its recent growth slope,
its staying power (favourites share and session length), how far its
current level is from the daily rate it would need to reach 100k, and
whether its recent days look like a one-day spike that fades. New launches
(a game only a few days old) are scored from their opening day instead of
a slope, and their probability is capped: launches are noisy and the
practice data shows even the strongest-looking launch breaks out only
about one time in eight.

Week-level behaviour is estimated from the whole snapshot: when the
platform's total daily visits in the second week are barely above the
first (ratio under 1.075) the week behaves like the practice weeks where
nothing broke out at all, so the answer is the empty list -- any pick in
such a week scores 0 while an empty list scores 1. Otherwise the list
length adapts to how many breakouts the model expects in total: 4, 6, 8
or 10 picks. Shorter lists win in quiet weeks because every extra pick
dilutes the score; longer lists win in viral weeks where more than ten
games break out.

Only the Python standard library is used. The program is deterministic:
no randomness, ties broken by game id.
"""

import glob
import json
import math
import os
import sys

# Logistic-regression weights, fitted on the 12 public practice snapshots
# (log-loss, L2 lambda 1.0). Feature order matches FEATURES below.
WEIGHTS = {
    "log_level": 0.226190,
    "slope7": 10.957456,
    "slope": 1.650852,
    "accel": -5.680778,
    "fav": 14.225980,
    "sess": 0.823743,
    "sess2": -0.442808,
    "log_need": -0.163454,
    "spike": -2.138364,
    "spike_hard": -2.172969,
    "nz": 2.456491,
    "is_launch": 1.012060,
    "log_last1": 0.912510,
    "log_age": -0.359483,
    "est_ratio": -1.033676,
    "all_ratio": 3.254676,
}
INTERCEPT = -14.580253

LAUNCH_CAP = 0.10        # launches break out ~1 time in 8 at best
EMPTY_GATE_RATIO = 1.075  # below this, the week looks like a no-breakout week
ELIGIBLE_VISITS = 25000
BREAKOUT_VISITS = 100000
MAX_PICKS = 10


def clip(value, low, high):
    return low if value < low else high if value > high else value


def log_linear(pairs, n):
    """Fit log(daily) ~ a + b * day over the nonzero days.

    Returns (slope, level), where level is the fitted value on the last
    day. With fewer than three nonzero days there is no slope to fit, so
    the level is just the most recent nonzero count.
    """
    if len(pairs) >= 3:
        xs = [i for i, _ in pairs]
        ys = [math.log(v) for _, v in pairs]
        m = len(xs)
        mx = sum(xs) / m
        my = sum(ys) / m
        den = sum((x - mx) ** 2 for x in xs)
        slope = 0.0
        if den:
            slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
        level = math.exp(my + slope * ((n - 1) - mx))
        return slope, level
    if pairs:
        return 0.0, float(pairs[-1][1])
    return 0.0, 0.0


def week_ratios(games):
    """Second-half / first-half total daily visits, for all games and
    for the established games (25k visits or more) alone.

    The window is split in half, so the same code works for the brief's
    7-day example as for the 14-day snapshots: with 14 days this is the
    second week over the first week.
    """
    def ratio(subset):
        n = len(subset[0]["daily_visits"]) if subset else 0
        half = max(n // 2, 1)
        first = sum(sum(g["daily_visits"][:half]) for g in subset)
        second = sum(sum(g["daily_visits"][half:]) for g in subset)
        return second / first if first > 0 else 1.0

    established = [g for g in games if g["visits"] >= ELIGIBLE_VISITS]
    return ratio(established), ratio(games)


def game_probability(game, est_ratio, all_ratio):
    """Breakout probability for one eligible game, plus launch flag."""
    daily = game["daily_visits"]
    n = len(daily)
    nonzero = [(i, v) for i, v in enumerate(daily) if v > 0]

    slope, level = log_linear(nonzero, n)
    slope7, _ = log_linear([(i, v) for i, v in nonzero if i >= n - 7], n)
    slope_early, _ = log_linear([(i, v) for i, v in nonzero if i < 7], n)

    last3 = sum(daily[-3:]) / 3.0 if n >= 3 else (float(daily[-1]) if daily else 0.0)
    last1 = float(daily[-1]) if daily else 0.0
    visits = game["visits"]
    age = game["days_since_release"]
    nz = len(nonzero)
    coverage = nz / max(min(age, n), 1)
    is_launch = 1.0 if (age <= 5 and nz <= 5 and coverage >= 0.8) else 0.0

    sess = clip(game["avg_session_min"], 0.0, 40.0)
    need = (BREAKOUT_VISITS - visits) / 30.0 / max(level, 1.0)

    feats = {
        "log_level": math.log(max(level, 1.0)),
        "slope7": clip(slope7, -0.05, 0.20),
        "slope": clip(slope, -0.05, 0.20),
        "accel": clip(slope7 - slope_early, -0.10, 0.10),
        "fav": clip(game["favorites"] / max(visits, 1), 0.0, 0.20),
        "sess": sess / 10.0,
        "sess2": (sess - 15.0) ** 2 / 100.0,
        "log_need": math.log(max(need, 0.05)),
        "spike": clip(last3 / max(level, 1.0), 0.0, 3.0),
        "spike_hard": 1.0 if last3 > 1.25 * max(level, 1.0) else 0.0,
        "nz": nz / 14.0,
        "is_launch": is_launch,
        "log_last1": math.log(max(last1, 1.0)),
        "log_age": math.log(max(age, 1)),
        "est_ratio": est_ratio,
        "all_ratio": all_ratio,
    }

    logit = INTERCEPT
    for name, weight in WEIGHTS.items():
        logit += weight * feats[name]
    logit = clip(logit, -30.0, 30.0)
    prob = 1.0 / (1.0 + math.exp(-logit))
    if is_launch:
        prob = min(prob, LAUNCH_CAP)
    return prob, is_launch


def choose_list_length(total_expected):
    """How many picks to output, from the expected number of breakouts
    in the whole snapshot."""
    if total_expected < 3.5:
        return 4
    if total_expected < 6.0:
        return 6
    if total_expected < 10.0:
        return 8
    return MAX_PICKS


def rank_snapshot(snapshot):
    games = snapshot.get("games", [])
    est_ratio, all_ratio = week_ratios(games)

    if all_ratio < EMPTY_GATE_RATIO:
        return []

    scored = []
    total_expected = 0.0
    for game in games:
        if game["visits"] >= ELIGIBLE_VISITS:
            continue
        prob, _ = game_probability(game, est_ratio, all_ratio)
        total_expected += prob
        scored.append((game["id"], prob))

    scored.sort(key=lambda item: (-item[1], item[0]))
    k = choose_list_length(total_expected)
    return [gid for gid, _ in scored[:k]]


def find_case():
    """Locate the mounted case: /input/<id>.in -> /output/<id>.out.

    Two explicit arguments override the paths (handy for local checks).
    """
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    inputs = sorted(glob.glob("/input/*.in"))
    if not inputs:
        raise SystemExit("no input file found in /input")
    in_path = inputs[0]
    case_id = os.path.splitext(os.path.basename(in_path))[0]
    return in_path, os.path.join("/output", case_id + ".out")


def main():
    in_path, out_path = find_case()
    with open(in_path, "r", encoding="utf-8-sig") as fh:
        snapshot = json.load(fh)
    ranked = rank_snapshot(snapshot)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
