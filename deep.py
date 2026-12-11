#!/usr/bin/env python3
"""Does baccarat's edge ever actually go positive? Asked with the exact odds, not an approximation.

An earlier pass at this used a model that treats the six cards of a hand as drawn independently
from the shoe. On a full shoe that is worth a hundredth of a percent. On an eight-card shoe it is
nonsense - it reported the tie bet at +1.39% where the true figure is -24.29% - and since the
whole question is about the end of a shoe, every opportunity it found was its own bias. Betting
them lost money at about six standard errors, which is how the error was caught.

So: exact odds, computed without replacement, at every hand of the deep shoe. The cost scales
with how many ranks are still present rather than with the number of hands, which makes this
affordable exactly where it matters.

    python3 -I deep.py            # 200 shoes
    python3 -I deep.py 500
"""

from __future__ import annotations

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import odds  # noqa: E402

BETS = ("banker", "player", "tie")
# Where the exact calculation takes over from the cheap one. Above this the approximation is
# good to a hundredth of a percent; below it, it is the thing being corrected for.
EXACT_BELOW = 80
# How far into the shoe to play. A real table cuts off 14 cards or more; 6 is the least that can
# deal one more hand, and is included to show what is being given up by cutting at all.
CUTS = (52, 26, 14, 6)


def play_shoe(rng: random.Random, cut: int, rows: list) -> None:
    """Deal one shoe to the cut card, recording the exact edge before every hand."""
    comp = odds.full_shoe()
    cards = [r for r, n in comp.items() for _ in range(n)]
    rng.shuffle(cards)

    def draw() -> int:
        r = cards.pop()
        comp[r] -= 1
        return r

    while len(cards) > max(cut, 6):
        left = len(cards)
        pr = (
            odds.probabilities_exact(comp) if left <= EXACT_BELOW else odds.probabilities(comp)
        )
        edges = {b: odds.edge(b, pr) for b in BETS}
        p1, b1, p2, b2 = draw(), draw(), draw(), draw()
        pl, bk = (p1 + p2) % 10, (b1 + b2) % 10
        if pl < 8 and bk < 8:
            p3 = None
            if pl <= 5:
                p3 = draw()
                pl = (pl + p3) % 10
            if odds.banker_draws(bk, p3):
                bk = (bk + draw()) % 10
        result = "banker" if bk > pl else ("player" if pl > bk else "tie")
        rows.append((left, edges, result))


def payoff(bet: str, result: str) -> float:
    if bet == result:
        return odds.PAYOUT[bet]
    if result == "tie" and bet in ("banker", "player"):
        return 0.0
    return -1.0


def main() -> int:
    shoes = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    rng = random.Random(20261110)

    print(f"=== Exact odds, {shoes} shoes dealt to six cards, every hand measured\n")
    rows: list = []
    play = 0
    for _ in range(shoes):
        play_shoe(rng, 6, rows)
        play += 1
    print(f"{len(rows):,} hands\n")

    print("How often is the edge positive, and how good does it get?\n")
    print(f"{'bet':8s} {'positive':>10s} {'count':>8s} {'best edge':>11s} {'mean edge':>11s}")
    for b in BETS:
        pos = [r[1][b] for r in rows if r[1][b] > 0]
        allv = [r[1][b] for r in rows]
        best = max(allv)
        print(f"{b:8s} {len(pos)/len(rows):9.3%} {len(pos):8d} {best:10.2%} "
              f"{sum(allv)/len(allv):10.3%}")

    print(f"\nBy depth:\n\n{'cards left':>11s} " + "".join(f"{b:>18s}" for b in BETS))
    for hi, lo in ((416, 120), (120, 80), (80, 52), (52, 26), (26, 14), (14, 6)):
        sel = [r for r in rows if lo <= r[0] < hi]
        if not sel:
            continue
        line = f"{f'{lo}-{hi}':>11s} "
        for b in BETS:
            n = sum(1 for r in sel if r[1][b] > 0)
            line += f"{n/len(sel):9.2%} of {len(sel):<6d}".ljust(18)
        print(line)

    print("\n=== If you only bet when the edge is positive\n")
    print(f"{'bet':8s} {'cut':>5s} {'hands':>8s} {'expected':>10s} {'realised':>10s} {'per shoe':>9s}")
    for cut in CUTS:
        for b in BETS:
            sel = [r for r in rows if r[0] > max(cut, 6) and r[1][b] > 0]
            if not sel:
                print(f"{b:8s} {cut:5d} {0:8d} {'-':>10s} {'-':>10s} {0.0:9.2f}")
                continue
            exp = sum(r[1][b] for r in sel) / len(sel)
            got = sum(payoff(b, r[2]) for r in sel) / len(sel)
            print(f"{b:8s} {cut:5d} {len(sel):8d} {exp:9.2%} {got:9.2%} "
                  f"{len(sel)/shoes:9.2f}")
        print()
    print("  expected - the mean exact edge on those hands")
    print("  realised - what was actually won per unit staked on them")
    print("  per shoe - how many such hands a shoe offers")
    print("\n  A real table cuts at 14 or more. The rows at cut 6 are there to show what the")
    print("  cut card is taking away, not because anybody gets to play them.")

    # The only number that decides the question. A shoe is about 80 hands and a hand takes
    # roughly half a minute at a live table, so a shoe is around forty minutes of sitting there.
    print("\n=== What it would take: betting one unit on every favourable hand and nothing else\n")
    minutes_per_shoe = 40.0
    print(f"{'bet':8s} {'cut':>5s} {'units/shoe':>11s} {'shoes per unit':>15s} {'hours per unit':>15s}")
    for cut in CUTS:
        for b in BETS:
            sel = [r for r in rows if r[0] > max(cut, 6) and r[1][b] > 0]
            per_shoe = sum(r[1][b] for r in sel) / shoes if sel else 0.0
            if per_shoe <= 0:
                print(f"{b:8s} {cut:5d} {0.0:11.5f} {'never':>15s} {'never':>15s}")
                continue
            shoes_needed = 1.0 / per_shoe
            print(f"{b:8s} {cut:5d} {per_shoe:11.5f} {shoes_needed:15.0f} "
                  f"{shoes_needed*minutes_per_shoe/60:15.0f}")
        print()
    print("  units/shoe     - expected profit per shoe, in betting units")
    print("  hours per unit - at roughly forty minutes a shoe, how long to win ONE unit")
    print("\n  That is the answer to when to bet larger: there is a moment, it is real, and it")
    print("  arrives too seldom and too small to be worth the chair. And it assumes betting")
    print("  nothing on every other hand, which no casino will let anyone do for long.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
