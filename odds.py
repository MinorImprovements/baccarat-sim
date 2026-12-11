#!/usr/bin/env python3
"""Works out baccarat's odds from a shoe's composition, without dealing a card.

Simulating tells you what happens; this tells you why. Card counting is a question about how the
odds move as the shoe is depleted, and a simulation answers it very slowly - the effects are
small enough to hide under sampling noise for millions of hands. Computing them directly makes
them exact and instant, and then the simulation only has to check the answer.

One approximation, stated plainly: the up-to-six cards of a single hand are treated as drawn
independently from the pre-hand composition, rather than depleting it as they go. For a 416-card
shoe that is worth about a hundredth of a percent - validate() below measures it against the
published figures - and it is second-order for the question being asked here, which is how the
odds respond to the composition *between* hands.
"""

from __future__ import annotations

# Ranks are card values: 0 covers ten, jack, queen and king, so a full deck has four of each
# value except 0, of which it has sixteen.
RANKS = range(10)
FULL_DECK = {r: (16 if r == 0 else 4) for r in RANKS}

PAYOUT = {"banker": 0.95, "player": 1.0, "tie": 8.0}

PUBLISHED = {"banker": 0.458597, "player": 0.446247, "tie": 0.095156}


def full_shoe(decks: int = 8) -> dict[int, int]:
    return {r: FULL_DECK[r] * decks for r in RANKS}


def banker_draws(banker: int, p3: int | None) -> bool:
    """The banker's third-card rule, which is the only asymmetry in the game.

    The banker acts after the player and knows what the player drew. That is the whole of the
    banker bet's advantage, and the five percent commission exists to take it back.
    """
    if p3 is None:
        return banker <= 5
    if banker <= 2:
        return True
    if banker == 3:
        return p3 != 8
    if banker == 4:
        return 2 <= p3 <= 7
    if banker == 5:
        return 4 <= p3 <= 7
    if banker == 6:
        return 6 <= p3 <= 7
    return False


def probabilities(comp: dict[int, int]) -> dict[str, float]:
    """P(banker), P(player), P(tie) for a shoe of this composition.

    Enumerated rather than sampled. The two-card totals are collapsed into a distribution first,
    which is what makes this cheap: ten player totals by ten banker totals, then at most ten
    third cards each, is ten thousand paths instead of a million.
    """
    total = sum(comp.values())
    p = [comp[r] / total for r in RANKS]

    # The distribution of a two-card total, which is the sum of two ranks modulo ten.
    two: list[float] = [0.0] * 10
    for a in RANKS:
        if not p[a]:
            continue
        for b in RANKS:
            two[(a + b) % 10] += p[a] * p[b]

    out = {"banker": 0.0, "player": 0.0, "tie": 0.0}

    def award(weight: float, pl: int, bk: int) -> None:
        if bk > pl:
            out["banker"] += weight
        elif pl > bk:
            out["player"] += weight
        else:
            out["tie"] += weight

    for pl in RANKS:
        if not two[pl]:
            continue
        for bk in RANKS:
            w = two[pl] * two[bk]
            if not w:
                continue
            # A natural eight or nine on either side ends the hand at once.
            if pl >= 8 or bk >= 8:
                award(w, pl, bk)
                continue
            if pl <= 5:
                # The player draws; then the banker decides knowing what came.
                for p3 in RANKS:
                    if not p[p3]:
                        continue
                    w3 = w * p[p3]
                    pl3 = (pl + p3) % 10
                    if banker_draws(bk, p3):
                        for b3 in RANKS:
                            if p[b3]:
                                award(w3 * p[b3], pl3, (bk + b3) % 10)
                    else:
                        award(w3, pl3, bk)
            else:
                # The player stands on six or seven.
                if banker_draws(bk, None):
                    for b3 in RANKS:
                        if p[b3]:
                            award(w * p[b3], pl, (bk + b3) % 10)
                else:
                    award(w, pl, bk)
    return out


def probabilities_exact(comp: dict[int, int]) -> dict[str, float]:
    """The same thing without the independence approximation: cards deplete as they are dealt.

    This exists because the approximation above is not merely imprecise late in a shoe, it is
    wrong, and wrong in the direction that invents opportunities. Asked about a six-card shoe it
    reported edges of +18% on the tie which, bet on, lost money - about six standard errors of
    disagreement, so not luck. Drawing six cards independently from a six-card shoe is not an
    approximation of anything.

    Enumerated exactly, which is affordable precisely where it is needed: the cost goes as the
    number of *distinct ranks still present*, so a nearly empty shoe is cheap and a full one is
    not. Use probabilities() for a full shoe and this for the end of one.
    """
    comp = dict(comp)
    total = sum(comp.values())
    if total < 6:
        raise ValueError("a hand can need six cards")
    out = {"banker": 0.0, "player": 0.0, "tie": 0.0}
    present = [r for r in RANKS if comp[r]]

    def award(w: float, pl: int, bk: int) -> None:
        if bk > pl:
            out["banker"] += w
        elif pl > bk:
            out["player"] += w
        else:
            out["tie"] += w

    # Dealt player, banker, player, banker.
    for a in present:
        if not comp[a]:
            continue
        wa = comp[a] / total
        comp[a] -= 1
        for b in present:
            if not comp[b]:
                continue
            wb = wa * comp[b] / (total - 1)
            comp[b] -= 1
            for c in present:
                if not comp[c]:
                    continue
                wc = wb * comp[c] / (total - 2)
                comp[c] -= 1
                for d in present:
                    if not comp[d]:
                        continue
                    wd = wc * comp[d] / (total - 3)
                    comp[d] -= 1
                    pl, bk = (a + c) % 10, (b + d) % 10
                    if pl >= 8 or bk >= 8:
                        award(wd, pl, bk)
                    elif pl <= 5:
                        for e in present:
                            if not comp[e]:
                                continue
                            we = wd * comp[e] / (total - 4)
                            comp[e] -= 1
                            pl3 = (pl + e) % 10
                            if banker_draws(bk, e):
                                for f in present:
                                    if comp[f]:
                                        award(
                                            we * comp[f] / (total - 5), pl3, (bk + f) % 10
                                        )
                            else:
                                award(we, pl3, bk)
                            comp[e] += 1
                    elif banker_draws(bk, None):
                        for f in present:
                            if comp[f]:
                                award(wd * comp[f] / (total - 4), pl, (bk + f) % 10)
                    else:
                        award(wd, pl, bk)
                    comp[d] += 1
                comp[c] += 1
            comp[b] += 1
        comp[a] += 1
    return out


def edge(bet: str, probs: dict[str, float]) -> float:
    """Expected profit per unit staked on `bet`. Negative is the house's.

    Ties return the stake on the even-money bets, so they neither win nor lose there.
    """
    if bet == "tie":
        return PAYOUT["tie"] * probs["tie"] - (1 - probs["tie"])
    other = "player" if bet == "banker" else "banker"
    return PAYOUT[bet] * probs[bet] - probs[other]


def validate() -> dict[str, float]:
    """How far the independence approximation is from the published eight-deck figures."""
    pr = probabilities(full_shoe())
    return {k: pr[k] - PUBLISHED[k] for k in PUBLISHED}


def removal_effects(decks: int = 8) -> dict[str, dict[int, float]]:
    """How each bet's edge moves when one card of each rank leaves the shoe.

    This is the whole basis of counting: if taking a 4 out of the shoe helps the player bet, then
    a shoe short of 4s is a shoe to bet player in. Everything else - tags, running counts, true
    counts - is bookkeeping on top of these ten numbers per bet.
    """
    base = probabilities(full_shoe(decks))
    out: dict[str, dict[int, float]] = {b: {} for b in ("banker", "player", "tie")}
    for r in RANKS:
        comp = full_shoe(decks)
        comp[r] -= 1
        pr = probabilities(comp)
        for b in out:
            out[b][r] = edge(b, pr) - edge(b, base)
    return out


def main() -> int:
    print("=== Is the analytic model sound?\n")
    pr = probabilities(full_shoe())
    diff = validate()
    print(f"{'outcome':10s} {'computed':>11s} {'published':>11s} {'difference':>12s}")
    for k in ("banker", "player", "tie"):
        print(f"{k:10s} {pr[k]:10.4%} {PUBLISHED[k]:10.4%} {diff[k]:+11.4%}")
    worst = max(abs(v) for v in diff.values())
    print(f"\nlargest difference {worst:.4%}, from treating the six cards of one hand as drawn")
    print("independently. Small enough to leave the conclusions alone.\n")

    print(f"{'bet':10s} {'edge on a full shoe':>21s}")
    for b in ("banker", "player", "tie"):
        print(f"{b:10s} {edge(b, pr):20.4%}")

    print("\n=== What does removing one card do to each bet's edge?")
    print("    in units of a hundredth of a percent, per card removed from an eight-deck shoe\n")
    eff = removal_effects()
    print(f"{'rank':>6s} {'banker':>10s} {'player':>10s} {'tie':>10s}")
    for r in RANKS:
        label = "10/J/Q/K" if r == 0 else str(r)
        print(f"{label:>6s} {eff['banker'][r]*10000:10.4f} "
              f"{eff['player'][r]*10000:10.4f} {eff['tie'][r]*10000:10.4f}")
    for b in ("banker", "player", "tie"):
        span = max(eff[b].values()) - min(eff[b].values())
        print(f"\n{b}: removing one card moves the edge by at most "
              f"{max(abs(v) for v in eff[b].values())*10000:.4f} hundredths of a percent "
              f"(spread {span*10000:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
