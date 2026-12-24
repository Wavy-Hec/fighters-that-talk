"""See how good a 2v2 agent really is: it plays matches against random buttons.

    python versus.py doom-2v2-talk
"""
import argparse
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from games import TEAM_GAMES, open_games


def play_off(games, brain):
    """The brain plays one team in every match and random buttons play the other. Returns the brain's points per match."""
    # The brain takes turns: players 0 and 2 in the first match, 1 and 3 in the next, and so on.
    ours = np.concatenate([first + n % 2 + np.array([0, 2]) for n, first in enumerate(range(0, games.num_envs, 4))])
    total, finished = np.zeros(games.num_envs), np.zeros(games.num_envs, bool)
    pictures = games.reset()
    while not finished.all():
        buttons = np.array([games.action_space.sample() for _ in range(games.num_envs)])
        buttons[ours] = brain.predict(pictures)[0][ours]
        pictures, points, over, _ = games.step(buttons)
        total += np.where(finished, 0, points)  # matches start over by themselves, but only the first one counts
        finished |= over
    return total[ours][::2]


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("game", choices=TEAM_GAMES)
    ask.add_argument("--matches", type=int, default=10)
    ask.add_argument("--runs", type=Path, default=Path("runs"))
    args = ask.parse_args()

    brain = PPO.load(args.runs / args.game / "agent.zip")
    games = open_games(args.game, args.matches)
    try:
        points = play_off(games, brain)
    finally:
        games.close()
    print(f"{args.game}: won {(points > 0).sum()} of {args.matches} matches against random buttons, "
          f"by {points.mean():+.1f} points on average")


if __name__ == "__main__":
    main()
