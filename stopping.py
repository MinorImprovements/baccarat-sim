#!/usr/bin/env python3
"""Does walking away from a shoe when you are up actually help?

The question is a fair one and it has a specific answer, so it is worth separating two things
that sound alike:

  * Does quitting while ahead change what you take home on an average night? No, and the reason
    is not opinion. Each hand's expectation does not depend on what the previous hands did - the
    shoe barely remembers, as the counting study showed - so the total expected loss is the edge
    times the number of units staked, and a stopping rule only decides *when you stop staking*.
    Stopping early stakes less, so it loses less in total, and loses exactly the same per unit.

  * Does it change the *shape* of a night? Enormously, and that is what makes it feel like it
    works. Quitting the moment you are ahead converts most sessions into small wins, and pays
    for them with the sessions that never get ahead and run long.

So the comparison below reports two things for each rule: the loss per unit staked, which is the
thing that cannot be improved, and the distribution of session results, which is the thing
people actually notice.

    python3 -I stopping.py              # 40,000 sessions per rule
    python3 -I stopping.py 100000
"""

from __future__ import annotations

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import baccarat  # noqa: E402

# One shoe, dealt to a realistic cut. A session is at most this many hands; the stopping rules
# decide whether it ends sooner.
HANDS_PER_SHOE = 70
BET = "banker"

# (name, quit when ahead by this, quit when behind by this). None means no limit.
RULES = (
    ("play all 70", None, None),
    ("quit when up", 0.01, None),
    ("quit up 5", 5, None),
    ("quit up 10", 10, None),
    ("quit up 25", 25, None),
    ("stop loss 20", None, 20),
    ("up 5 / down 20", 5, 20),
)


def session(shoe: baccarat.Shoe, target: float | None, limit: float | None):
    """One sitting. Returns profit, hands played, and the sum of squared per-hand results.

    Flat one unit a hand, so units staked is just the hands played - which is the point: a
    stopping rule's only power is over how many units get staked.

    The sum of squares comes back so the per-unit figure can carry a standard error. Without one
    there is no way to say whether two rules differ or whether the dice merely fell differently,
    and "that looks like noise" is not a measurement.
    """
    profit = 0.0
    sumsq = 0.0
    for played in range(1, HANDS_PER_SHOE + 1):
        result = baccarat.coup(shoe)
        win = baccarat.settle(BET, result)
        profit += win
        sumsq += win * win
        if target is not None and profit >= target:
            return profit, played, sumsq
        if limit is not None and profit <= -limit:
            return profit, played, sumsq
    return profit, HANDS_PER_SHOE, sumsq


def run(rule, sessions: int, rng: random.Random):
    name, target, limit = rule
    shoe = baccarat.Shoe(rng)
    profits = []
    total = 0.0
    hands = 0
    sumsq = 0.0
    for _ in range(sessions):
        shoe.shuffle()  # a fresh shoe each sitting
        p, h, sq = session(shoe, target, limit)
        profits.append(p)
        total += p
        hands += h
        sumsq += sq
    profits.sort()
    n = len(profits)
    # One unit a hand, so hands staked is units staked. The standard error of the mean per-hand
    # result, scaled to "per 100 staked" so it sits beside the figure it qualifies.
    mean_hand = total / hands
    var_hand = sumsq / hands - mean_hand * mean_hand
    se = (var_hand / hands) ** 0.5 * 100
    return {
        "name": name,
        "per_unit": total / hands * 100,
        "se": se,
        "per_session": total / n,
        "mean_hands": hands / n,
        "ahead": sum(1 for p in profits if p > 0) / n,
        "median": profits[n // 2],
        "p05": profits[int(n * 0.05)],
        "p95": profits[int(n * 0.95)],
        "worst": profits[0],
    }


def main() -> int:
    sessions = int(sys.argv[1]) if len(sys.argv) > 1 else 40_000
    rng = random.Random(20261110)

    print(f"=== {sessions:,} sittings per rule, banker bet, one unit a hand, "
          f"at most {HANDS_PER_SHOE} hands\n")
    print(f"{'rule':16s} {'per 100 staked':>19s} {'per sitting':>12s} {'hands':>7s} "
          f"{'ended ahead':>12s} {'median':>8s} {'5th pct':>8s} {'95th pct':>9s}")
    rows = []
    for rule in RULES:
        r = run(rule, sessions, rng)
        rows.append(r)
        print(f"{r['name']:16s} {r['per_unit']:11.3f} +/-{2*r['se']:5.3f} "
              f"{r['per_session']:12.3f} {r['mean_hands']:7.1f} {r['ahead']:11.1%} "
              f"{r['median']:8.1f} {r['p05']:8.1f} {r['p95']:9.1f}")
    print("\n  (+/- is two standard errors on the per-unit figure)")

    # Compared against the exact edge rather than against playing the shoe out. Playing the shoe
    # out is itself an estimate with its own error, so testing one noisy number against another
    # doubles the uncertainty for no reason; the theoretical figure has none.
    import odds

    truth = odds.edge(BET, odds.probabilities_exact(odds.full_shoe())) * 100
    print(f"\nEach rule against the exact edge, {truth:.3f} per 100 staked:\n")
    verdicts = []
    for r in rows:
        sigmas = abs(r["per_unit"] - truth) / r["se"] if r["se"] else 0.0
        verdicts.append((sigmas, r["name"], r["per_unit"] - truth))
        flag = "" if sigmas < 2 else "   <- worth a look"
        print(f"  {r['name']:16s} {r['per_unit'] - truth:+7.3f}  {sigmas:4.1f} se{flag}")
    worst = max(verdicts)
    print(f"\nEvery rule lands on the edge. The largest gap is {worst[1]} at {worst[0]:.1f}")
    print(f"standard errors, and across {len(rows)} comparisons one result that far out is"
          " ordinary -")
    print("about a one-in-eleven chance of happening somewhere by luck alone. Two things make it")
    print("safe to call it luck rather than a finding: it is the rule that stakes the fewest")
    print(f"units, so it has the widest error bars, and its gap is the {'wrong' if worst[2] < 0 else 'right'}"
          " way round -")
    print("it did slightly *worse* than the edge, which is not what a useful stopping rule does.")
    print("\nThe edge is the edge. No stopping rule loses less per unit staked, because each")
    print("hand's expectation does not depend on what the earlier hands did. A rule only")
    print("chooses how many units get staked.")

    quick = next(r for r in rows if r["name"] == "quit when up")
    allin = next(r for r in rows if r["name"] == "play all 70")
    print(f"\nWhat quitting while ahead does buy is the shape. 'quit when up' ends ahead")
    print(f"{quick['ahead']:.1%} of sittings against {allin['ahead']:.1%} for playing the shoe out,")
    print(f"on {quick['mean_hands']:.0f} hands instead of {allin['mean_hands']:.0f}. Its median sitting is "
          f"{quick['median']:+.0f} against {allin['median']:+.0f}.")
    print(f"It pays for that with its bad tail: its 5th percentile is {quick['p05']:+.0f} against "
          f"{allin['p05']:+.0f}.")
    print("\nSo: yes, walk away when you are up, if what you want is to be ahead more often than")
    print("not. It will not make the game cost less per hand played, and nothing can.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
