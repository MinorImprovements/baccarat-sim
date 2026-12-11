#!/usr/bin/env python3
"""Simulates Punto Banco baccarat, to see what the math actually does to a bankroll.

Nothing here touches any app. It deals cards, applies the real third-card rules, and counts.

The point of the exercise: baccarat has no decisions in it. Once the bet is placed, every card
is dealt by a fixed table - no choice, no skill, no information to act on. So the only questions
worth asking are what the edge is, and what betting systems do to the shape of the losses. Both
are answered by dealing a lot of hands and keeping count.

    python3 -I baccarat.py              # validate the rules, then the edges, then the systems
    python3 -I baccarat.py 2000000      # with a different number of hands
"""

from __future__ import annotations

import random
import sys

DECKS = 8
# Card values: ace is 1, two through nine face value, ten and the faces count zero.
DECK = [1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 0, 0, 0] * 4
# Where the cut card sits. A real shoe is not dealt to the last card; it is reshuffled with some
# left. This matters only for card-counting questions, and baccarat barely rewards those.
RESHUFFLE_AT = 20

# Published figures for an eight-deck shoe, to check the rules against. If these do not come out
# the third-card table is wrong, and everything downstream of it is fiction.
EXPECTED = {"banker": 0.458597, "player": 0.446247, "tie": 0.095156}

# What each bet pays when it wins. A banker win is paid at even money less five percent
# commission, which is where most of its edge comes from; the tie is usually 8:1.
PAYOUT = {"banker": 0.95, "player": 1.0, "tie": 8.0}


class Shoe:
    """Eight decks, shuffled, reshuffled when it runs low."""

    def __init__(self, rng: random.Random, decks: int = DECKS) -> None:
        self.rng = rng
        self.decks = decks
        self.cards: list[int] = []
        self.shuffle()

    def shuffle(self) -> None:
        self.cards = DECK * self.decks
        self.rng.shuffle(self.cards)

    def draw(self) -> int:
        if len(self.cards) < RESHUFFLE_AT:
            self.shuffle()
        return self.cards.pop()


def coup(shoe: Shoe) -> str:
    """One hand, start to finish. Returns "banker", "player" or "tie".

    The third-card rules are the whole of baccarat, and they are not symmetric - the banker acts
    after the player and knows what the player drew, which is exactly why the banker bet wins
    more often and why it is taxed five percent to compensate.
    """
    p1, b1, p2, b2 = shoe.draw(), shoe.draw(), shoe.draw(), shoe.draw()
    player = (p1 + p2) % 10
    banker = (b1 + b2) % 10

    # A natural eight or nine ends the hand at once, with no third card for either side.
    if player >= 8 or banker >= 8:
        return _winner(player, banker)

    # The player draws on 0 to 5 and stands on 6 or 7.
    p3 = None
    if player <= 5:
        p3 = shoe.draw()
        player = (player + p3) % 10

    # The banker's rule depends on whether the player drew, and on what.
    if p3 is None:
        if banker <= 5:
            banker = (banker + shoe.draw()) % 10
    else:
        if banker <= 2:
            draws = True
        elif banker == 3:
            draws = p3 != 8
        elif banker == 4:
            draws = 2 <= p3 <= 7
        elif banker == 5:
            draws = 4 <= p3 <= 7
        elif banker == 6:
            draws = 6 <= p3 <= 7
        else:  # seven stands
            draws = False
        if draws:
            banker = (banker + shoe.draw()) % 10

    return _winner(player, banker)


def _winner(player: int, banker: int) -> str:
    if banker > player:
        return "banker"
    if player > banker:
        return "player"
    return "tie"


def settle(bet: str, result: str) -> float:
    """What one unit on `bet` returns, as profit. A tie pushes the player and banker bets."""
    if bet == result:
        return PAYOUT[bet]
    if result == "tie" and bet in ("banker", "player"):
        return 0.0  # a push: the stake comes back
    return -1.0


# ---------------------------------------------------------------- the three questions


def validate(hands: int, rng: random.Random) -> dict[str, float]:
    """Deal hands and compare the outcome rates with the published ones."""
    shoe = Shoe(rng)
    counts = {"banker": 0, "player": 0, "tie": 0}
    for _ in range(hands):
        counts[coup(shoe)] += 1
    return {k: v / hands for k, v in counts.items()}


def edges(rates: dict[str, float]) -> dict[str, float]:
    """The house edge on each bet, as a fraction of the amount staked.

    Ties push the even-money bets, so their edge is computed over all hands including the pushes,
    which is the convention the published 1.06% and 1.24% use.
    """
    out = {}
    for bet in ("banker", "player", "tie"):
        ev = rates[bet] * PAYOUT[bet]
        if bet == "tie":
            ev -= 1 - rates["tie"]
        else:
            # Loses when the other side wins; a tie returns the stake.
            other = "player" if bet == "banker" else "banker"
            ev -= rates[other]
        out[bet] = -ev
    return out


def session(
    rng: random.Random,
    bet: str,
    system: str,
    bankroll: float,
    base: float,
    hands: int,
    table_max: float,
) -> tuple[float, bool, int]:
    """One sitting. Returns the final bankroll, whether it went broke, and hands played.

    Two systems, which is enough to make the point:

      flat       - the same stake every hand.
      martingale - double after a loss, back to base after a win. The system everyone
                   reinvents. It converts a high chance of a small win into a small chance
                   of a catastrophic loss, and the table maximum is what stops it working
                   even in theory.
    """
    money = bankroll
    stake = base
    for played in range(1, hands + 1):
        stake = min(stake, table_max)
        if stake > money:
            return money, True, played  # cannot cover the next bet
        result = coup(session.shoe)
        profit = settle(bet, result)
        money += stake * profit
        if money <= 0:
            return 0.0, True, played
        if system == "martingale":
            if profit < 0:
                stake *= 2
            elif profit > 0:
                stake = base
            # a push leaves the stake where it is
        else:
            stake = base
    return money, False, hands


def run_sessions(rng: random.Random, bet: str, system: str, trials: int, **kw) -> dict[str, float]:
    """Many sittings, reported as a handful of numbers.

    The mean and the median are both given because for a martingale they say opposite things,
    and the share of sittings that end ahead is given because that is the number the system is
    sold on.
    """
    session.shoe = Shoe(rng)
    finals = []
    broke = 0
    for _ in range(trials):
        money, bust, _ = session(rng, bet, system, **kw)
        finals.append(money)
        broke += bust
    finals.sort()
    start = kw["bankroll"]
    return {
        "mean": sum(finals) / len(finals),
        "median": finals[len(finals) // 2],
        "ruin": broke / trials,
        "ahead": sum(1 for f in finals if f > start) / trials,
        "worst": finals[0],
        "best": finals[-1],
    }


def martingale_recovery(commission: float = 0.05) -> list[tuple[int, float]]:
    """What a winning martingale sequence actually nets, once commission is counted.

    Doubling after a loss assumes a win returns the whole sequence plus one unit. On the banker
    bet it does not, because the win is paid at 0.95. Losses of 1+2+...+2^(k-1) is 2^k - 1, and
    the win at stake 2^k pays (1-c)*2^k, so the net is 1 - c*2^k units - which falls as the
    sequence lengthens and eventually goes negative. Past that point the system loses money on
    sequences it *wins*.
    """
    return [(k, 1 - commission * (2 ** k)) for k in range(0, 8)]


def main() -> int:
    hands = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
    rng = random.Random(20261110)

    print(f"=== Are the rules right?  {hands:,} hands, {DECKS} decks\n")
    rates = validate(hands, rng)
    print(f"{'outcome':10s} {'simulated':>11s} {'published':>11s} {'difference':>11s}")
    worst = 0.0
    for k in ("banker", "player", "tie"):
        d = rates[k] - EXPECTED[k]
        worst = max(worst, abs(d))
        print(f"{k:10s} {rates[k]:10.4%} {EXPECTED[k]:10.4%} {d:+10.4%}")
    print(f"\nlargest difference {worst:.4%} - "
          f"{'the third-card rules check out' if worst < 0.002 else 'TOO BIG, the rules are wrong'}")

    print("\n=== What does each bet cost?")
    print("    exact, from the published probabilities; simulated, from the hands above\n")
    ed = edges(rates)
    exact = edges(EXPECTED)
    print(f"{'bet':10s} {'pays':>7s} {'exact':>9s} {'simulated':>11s} {'per 100 staked':>16s}")
    for k in ("banker", "player", "tie"):
        pays = f"{PAYOUT[k]:g}:1" if k == "tie" else ("0.95:1" if k == "banker" else "1:1")
        print(f"{k:10s} {pays:>7s} {exact[k]:8.3%} {ed[k]:10.3%} {-exact[k]*100:15.2f}")
    print("\nBanker is the least bad bet and it still loses. The tie is a trap: it costs")
    print(f"{exact['tie']/exact['banker']:.0f} times as much per unit staked as the banker bet.")

    print("\n=== Does a betting system help?  1,000 sittings of 200 hands on banker")
    print("    bankroll 1,000 units, base stake 10, table maximum 500\n")
    common = dict(bankroll=1000.0, base=10.0, hands=200, table_max=500.0)
    cols = f"{'system':12s} {'mean':>8s} {'median':>8s} {'ended ahead':>12s} {'went broke':>11s} {'worst':>8s}"
    print(cols)
    stats = {}
    for system in ("flat", "martingale"):
        s = run_sessions(rng, "banker", system, 1000, **common)
        stats[system] = s
        print(f"{system:12s} {s['mean']:8.0f} {s['median']:8.0f} "
              f"{s['ahead']:11.1%} {s['ruin']:10.1%} {s['worst']:8.0f}")

    f, m = stats["flat"], stats["martingale"]
    print(f"\nThe martingale buys a {m['ahead'] - f['ahead']:+.1%} change in how often a sitting ends ahead")
    print(f"({m['ahead']:.1%} against {f['ahead']:.1%}) and pays for it with a {m['ruin']:.1%} chance of losing the")
    print(f"whole bankroll, against {f['ruin']:.1%} flat. Its median sitting ends at {m['median']:.0f} rather than")
    print(f"{f['median']:.0f}. That is the entire trade, and the mean is unmoved by it: {m['mean']:.0f} against {f['mean']:.0f},")
    print("both of them just the edge grinding away.")
    print("\nWhat is specific to baccarat is that the doubling does not even recover the")
    print("sequence here, which the usual story about martingales assumes it does:\n")
    print(f"{'losses before the win':>22s} {'net result of the sequence':>28s}")
    for k, net in martingale_recovery():
        note = "" if net > 0 else "   <- won the hand and still lost money"
        print(f"{k:>22d} {net:+27.2f}{note}")
    print("\nA banker win pays 0.95, not 1, so the recovery is short by 5% of the stake - and")
    print("the stake is doubling. After five losses the sequence nets a loss even when it wins.")
    print("The commission that makes banker the best bet to make flat is the thing that breaks")
    print("the doubling system on it.")
    print("\nNo system changes the edge, because nothing can: once the bet is down, every card")
    print("is dealt by a fixed table and there is not a single decision left in the game.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
