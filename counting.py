#!/usr/bin/env python3
"""Card counting at baccarat: builds a count from the removal effects, then tests whether
betting on it is worth anything.

The chain of reasoning, so the numbers can be argued with:

  1. odds.removal_effects gives how each bet's edge moves when one card of each rank leaves the
     shoe. Those ten numbers per bet are the entire basis of counting; everything else is
     bookkeeping.
  2. Since the edge moves by effect_r for each rank-r card gone, a running total of the effects
     of the cards already dealt estimates where the edge now stands. That total is the count,
     and the per-rank effects are its tags.
  3. That estimate is first-order. It is checked here against the exact edge recomputed from the
     real remaining composition, because a linear approximation is exactly the thing that fails
     late in a shoe - which is where counting would have to work.
  4. Then the only question that matters: how often does the edge actually go positive, by how
     much, and does betting more at those moments beat betting flat.

    python3 -I counting.py
    python3 -I counting.py 400 2000000     # shoes for the accuracy study, hands for the betting
"""

from __future__ import annotations

import os
import random
import sys

# Isolated mode drops the script's own directory from the path, so odds.py has to be found by
# hand. Worth running isolated: it keeps anything else on this machine from shadowing an import.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import odds  # noqa: E402

# How finely the tags are rounded. The effects run from about -11 to +7 hundredths of a percent
# for the tie, so a scale of one unit per hundredth keeps them as small integers without losing
# their ordering.
TAG_SCALE = 1.0

# A real counter uses whole numbers. These are the effects rounded, which is what makes the
# difference between a model and something a person could carry in their head.
ROUND_TAGS = True


def tags(bet: str, decks: int = 8) -> dict[int, float]:
    """The per-rank tags for a bet, in hundredths of a percent of edge per card dealt."""
    eff = odds.removal_effects(decks)[bet]
    raw = {r: eff[r] * 10000 * TAG_SCALE for r in odds.RANKS}
    if ROUND_TAGS:
        return {r: round(v) for r, v in raw.items()}
    return raw


class Shoe:
    """A shoe that knows what is left in it, so the exact edge can be recomputed at any point."""

    def __init__(self, rng: random.Random, decks: int = 8) -> None:
        self.rng = rng
        self.decks = decks
        self.reset()

    def reset(self) -> None:
        self.comp = odds.full_shoe(self.decks)
        self.cards = [r for r, n in self.comp.items() for _ in range(n)]
        self.rng.shuffle(self.cards)
        self.count = {b: 0.0 for b in ("banker", "player", "tie")}

    def remaining(self) -> int:
        return len(self.cards)

    def draw(self, tagset: dict[str, dict[int, float]]) -> int:
        r = self.cards.pop()
        self.comp[r] -= 1
        for b, t in tagset.items():
            self.count[b] += t[r]
        return r


def deal(shoe: Shoe, tagset) -> str:
    """One hand, using the real third-card rules, depleting the shoe as it goes."""
    p1, b1, p2, b2 = (shoe.draw(tagset) for _ in range(4))
    pl, bk = (p1 + p2) % 10, (b1 + b2) % 10
    if pl >= 8 or bk >= 8:
        return _winner(pl, bk)
    p3 = None
    if pl <= 5:
        p3 = shoe.draw(tagset)
        pl = (pl + p3) % 10
    if odds.banker_draws(bk, p3):
        bk = (bk + shoe.draw(tagset)) % 10
    return _winner(pl, bk)


def _winner(pl: int, bk: int) -> str:
    if bk > pl:
        return "banker"
    if pl > bk:
        return "player"
    return "tie"


# ---------------------------------------------------------------- does the count track the edge?


def accuracy(shoes: int, rng: random.Random, min_cards: int = 12):
    """Compare the count's estimate with the exact edge, and record how high the edge ever gets.

    The exact edge is a property of the composition, not of what happened, so every hand gives a
    clean observation and no averaging over outcomes is needed.
    """
    tagset = {b: tags(b) for b in ("banker", "player", "tie")}
    base = {b: odds.edge(b, odds.probabilities(odds.full_shoe())) for b in tagset}
    shoe = Shoe(rng)
    rows = []
    for _ in range(shoes):
        shoe.reset()
        while shoe.remaining() > min_cards:
            pr = odds.probabilities(shoe.comp)
            rows.append(
                (
                    shoe.remaining(),
                    {b: odds.edge(b, pr) for b in tagset},
                    {b: base[b] + shoe.count[b] / 10000.0 for b in tagset},
                )
            )
            deal(shoe, tagset)
    return rows


def report_accuracy(rows) -> None:
    bets = ("banker", "player", "tie")
    print(f"{'bet':8s} {'mean |error| of the count':>26s} {'worst':>9s}")
    for b in bets:
        errs = [abs(r[1][b] - r[2][b]) for r in rows]
        print(f"{b:8s} {sum(errs)/len(errs)*100:25.4f}% {max(errs)*100:8.4f}%")
    print("\n  (error is the count's estimate of the edge against the exact edge, in percent)")

    print(f"\n{'bet':8s} {'hands with a positive edge':>27s} {'best edge seen':>16s}")
    for b in bets:
        pos = [r[1][b] for r in rows if r[1][b] > 0]
        best = max(r[1][b] for r in rows)
        print(f"{b:8s} {len(pos)/len(rows):26.3%} {best:15.3%}")

    print(f"\n{'cards left':>11s} " + "".join(f"{b:>22s}" for b in bets))
    buckets = [(416, 300), (300, 200), (200, 120), (120, 60), (60, 30), (30, 12)]
    for hi, lo in buckets:
        sel = [r for r in rows if lo <= r[0] < hi]
        if not sel:
            continue
        line = f"{f'{lo}-{hi}':>11s} "
        for b in bets:
            pos = sum(1 for r in sel if r[1][b] > 0) / len(sel)
            line += f"  {pos:7.2%} positive".ljust(22)
        print(line)


# ---------------------------------------------------------------- is it worth betting on?


def payoff(bet: str, result: str) -> float:
    if bet == result:
        return odds.PAYOUT[bet]
    if result == "tie" and bet in ("banker", "player"):
        return 0.0
    return -1.0


BETS = ("banker", "player", "tie")


def bet_pass(hands: int, rng: random.Random, spread: float, cut: int):
    """All three bets in one pass, which is the only way this is affordable.

    The exact edge costs about 0.6 ms to work out, and it is the same calculation for all three
    bets - so computing it once per hand and settling three wagers against it is three times
    faster than running the experiment three times, and uses identical cards for each.
    """
    tagset = {b: tags(b) for b in BETS}
    shoe = Shoe(rng)
    shoe.reset()
    acc = {
        b: {
            "flat": 0.0, "staked": 0.0, "counted": 0.0, "cstaked": 0.0,
            "raised": 0, "edge": 0.0,
            # And the limit case of betting smaller: betting nothing at all unless the edge is
            # positive. This is the only strategy that can win, so it is the one worth measuring
            # - "spread the bet" is a compromise between it and playing every hand.
            "sel": 0.0, "sel_n": 0,
        }
        for b in BETS
    }
    played = 0
    while played < hands:
        if shoe.remaining() <= max(cut, 6):
            shoe.reset()
        pr = odds.probabilities(shoe.comp)
        true_edge = {b: odds.edge(b, pr) for b in BETS}
        result = deal(shoe, tagset)
        for b in BETS:
            a = acc[b]
            win = payoff(b, result)
            stake = spread if true_edge[b] > 0 else 1.0
            if true_edge[b] > 0:
                a["raised"] += 1
                a["edge"] += true_edge[b]
                a["sel"] += win
                a["sel_n"] += 1
            a["flat"] += win
            a["staked"] += 1.0
            a["counted"] += win * stake
            a["cstaked"] += stake
        played += 1
    out = {}
    for b in BETS:
        a = acc[b]
        out[b] = {
            "flat_per100": a["flat"] / a["staked"] * 100,
            "counted_per100": a["counted"] / a["cstaked"] * 100,
            "raised": a["raised"] / played,
            "raised_n": a["raised"],
            "mean_edge_raised": (a["edge"] / a["raised"]) if a["raised"] else 0.0,
            # What was actually won per 100 staked by only ever betting when ahead, and on how
            # many hands. The expected edge says this must be positive; whether it came out
            # positive on this many hands is a separate question, and the point of printing both.
            "sel_per100": (a["sel"] / a["sel_n"] * 100) if a["sel_n"] else 0.0,
            "sel_n": a["sel_n"],
        }
    return out


def bet_sessions(hands: int, rng: random.Random, spread: float, bet: str, cut: int):
    """Play `hands` hands, staking more when the edge is genuinely positive.

    The signal here is the *exact* edge, recomputed from the real remaining composition - not the
    linear count, which the accuracy study above shows cannot see these situations at all. That
    is deliberate and it is the interesting case: a person cannot track ten rank counts and solve
    the game between hands, but a program can, so this is the best that counting could ever do
    rather than the best a human could do.

    `cut` is where the cut card sits: the number of cards left when the shoe is retired. This is
    the parameter that decides the whole question, because the positive edges live in the last
    few cards and the cut card is what makes them unreachable.
    """
    tagset = {b: tags(b) for b in ("banker", "player", "tie")}
    shoe = Shoe(rng)
    shoe.reset()
    flat = counted = 0.0
    flat_staked = counted_staked = 0.0
    raised = 0
    edge_when_raised = 0.0
    played = 0
    while played < hands:
        if shoe.remaining() <= max(cut, 6):
            shoe.reset()
        true_edge = odds.edge(bet, odds.probabilities(shoe.comp))
        favourable = true_edge > 0
        stake = spread if favourable else 1.0
        if favourable:
            raised += 1
            edge_when_raised += true_edge
        result = deal(shoe, tagset)
        win = payoff(bet, result)
        flat += win
        flat_staked += 1.0
        counted += win * stake
        counted_staked += stake
        played += 1
    return {
        "flat": flat,
        "flat_per100": flat / flat_staked * 100,
        "counted": counted,
        "counted_per100": counted / counted_staked * 100,
        "raised": raised / played,
        "mean_edge_raised": (edge_when_raised / raised) if raised else 0.0,
    }


def main() -> int:
    shoes = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    hands = int(sys.argv[2]) if len(sys.argv) > 2 else 500_000
    rng = random.Random(20261110)

    print("=== The tags, in hundredths of a percent of edge per card dealt\n")
    tagset = {b: tags(b) for b in ("banker", "player", "tie")}
    print(f"{'rank':>8s} {'banker':>8s} {'player':>8s} {'tie':>8s}")
    for r in odds.RANKS:
        label = "10/J/Q/K" if r == 0 else str(r)
        print(f"{label:>8s} {tagset['banker'][r]:8.0f} {tagset['player'][r]:8.0f} "
              f"{tagset['tie'][r]:8.0f}")
    print("\nThe banker and player tags are nearly mirror images, which is the game telling you")
    print("something: a shoe that favours one disfavours the other by almost exactly as much, so")
    print("there is no composition that is good for both and none that is good for either by")
    print("much. The tie's tags are an order of magnitude larger.")

    print(f"\n=== Does the count track the real edge?  {shoes} shoes, every hand measured\n")
    rows = accuracy(shoes, rng)
    print(f"{len(rows):,} hands observed\n")
    report_accuracy(rows)

    print("\nThe count cannot see the good shoes. Those edges come from compositions so")
    print("lopsided that a first-order estimate is nowhere near them: the tie count would have")
    print("to reach +1412 to call its edge positive, and its tags top out at +7 a card. So the")
    print("test below uses the exact edge instead, recomputed from the real remaining")
    print("composition every hand. No person could do that; a program can. It therefore measures")
    print("the best that counting could ever manage, not the best a human could.")

    print(f"\n=== Betting on the exact edge.  {hands:,} hands, stake 1, or 10 when ahead")
    print("    the cut card decides this, so it is varied\n")
    print(f"{'bet':8s} {'cut':>5s} {'flat /100':>10s} {'spread /100':>12s} "
          f"{'favourable':>11s} {'edge then':>10s} {'only-then /100':>15s}")
    for cut in (52, 26, 12, 6):
        res = bet_pass(hands, rng, spread=10.0, cut=cut)
        for bet in BETS:
            r = res[bet]
            only = f"{r['sel_per100']:+8.2f} on {r['sel_n']:d}" if r["sel_n"] else "never arose"
            print(f"{bet:8s} {cut:5d} {r['flat_per100']:9.3f} {r['counted_per100']:11.3f} "
                  f"{r['raised_n']:7d} {r['mean_edge_raised']:10.2%} {only:>15s}")
        print()
    print("  flat /100      - lost per 100 staked betting every hand the same")
    print("  spread /100    - the same, staking 10 instead of 1 when ahead")
    print("  favourable     - hands where the exact edge was positive, out of "
          f"{hands:,}")
    print("  edge then      - the mean edge on those hands")
    print("  only-then /100 - what was actually won per 100 staked betting ONLY those hands,")
    print("                   and how many hands that was. This is the limit of betting")
    print("                   smaller: betting nothing. It is the only version that can win.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
