"""See how good an agent really is, compared with pressing random buttons.

    python versus.py pokemon
    python versus.py doom-2v2-talk

In a solo game both play on their own and you get their average scores. In a 2v2 game they play each other.
"""
import argparse
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from games import ALL_GAMES, TEAM_GAMES, open_games


def random_buttons(games):
    return np.array([games.action_space.sample() for _ in range(games.num_envs)])


def one_try_each(games, choose):
    """Every copy of a solo game plays one try. Returns the game's own score for each."""
    scores, pictures = np.full(games.num_envs, np.nan), games.reset()
    while np.isnan(scores).any():
        pictures, _, _, infos = games.step(choose(pictures))
        for copy, info in enumerate(infos):
            if "episode" in info and np.isnan(scores[copy]):
                scores[copy] = info["episode"]["r"]
    return scores


def play_off(games, brain):
    """The brain plays one team in every match and random buttons play the other. Returns the brain's points per match."""
    # The brain takes turns: players 0 and 2 in the first match, 1 and 3 in the next, and so on.
    ours = np.concatenate([first + n % 2 + np.array([0, 2]) for n, first in enumerate(range(0, games.num_envs, 4))])
    total, finished = np.zeros(games.num_envs), np.zeros(games.num_envs, bool)
    pictures = games.reset()
    while not finished.all():
        buttons = random_buttons(games)
        buttons[ours] = brain.predict(pictures)[0][ours]
        pictures, points, over, _ = games.step(buttons)
        total += np.where(finished, 0, points)  # matches start over by themselves, but only the first one counts
        finished |= over
    return total[ours][::2]


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("game", choices=ALL_GAMES)
    ask.add_argument("--games", type=int, default=8, help="how many tries or matches to play")
    ask.add_argument("--runs", type=Path, default=Path("runs"))
    args = ask.parse_args()

    brain = PPO.load(args.runs / args.game / "agent.zip")
    games = open_games(args.game, copies=args.games)
    try:
        if args.game in TEAM_GAMES:
            points = play_off(games, brain)
            print(f"{args.game}: won {(points > 0).sum()} of {args.games} matches against random buttons, "
                  f"by {points.mean():+.1f} points on average")
        else:
            agent = one_try_each(games, lambda pictures: brain.predict(pictures)[0])
            chance = one_try_each(games, lambda pictures: random_buttons(games))
            print(f"{args.game}: {agent.mean():.1f} points on average over {args.games} tries, "
                  f"against {chance.mean():.1f} for random buttons")
    finally:
        games.close()


if __name__ == "__main__":
    main()
