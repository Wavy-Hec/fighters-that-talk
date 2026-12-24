"""See how good an agent really is, compared with pressing random buttons.

    python versus.py pokemon
    python versus.py doom-2v2-talk

In a solo game both play on their own and you get their average scores. In a 2v2 game they play each other.
If you have trained both 2v2 Doom teams, the one that talks also plays the one that cannot.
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


def play_off(games, brain, rivals):
    """The brain plays one team in every match and the rivals play the other. Returns the brain's points per match."""
    # The brain takes turns: players 0 and 2 in the first match, 1 and 3 in the next, and so on.
    ours = np.concatenate([first + n % 2 + np.array([0, 2]) for n, first in enumerate(range(0, games.num_envs, 4))])
    total, finished = np.zeros(games.num_envs), np.zeros(games.num_envs, bool)
    pictures = games.reset()
    while not finished.all():
        buttons = rivals(pictures)
        buttons[ours] = brain.predict(pictures)[0][ours]
        pictures, points, over, _ = games.step(buttons)
        total += np.where(finished, 0, points)  # matches start over by themselves, but only the first one counts
        finished |= over
    return total[ours][::2].round(2)  # to a computer 0.05 + 0.1 - 0.15 is not quite 0, but it is a draw


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("game", choices=ALL_GAMES)
    ask.add_argument("--games", type=int, default=8, help="how many tries or matches to play")
    ask.add_argument("--runs", type=Path, default=Path("runs"))
    args = ask.parse_args()

    agent = args.runs / args.game / "agent.zip"
    if not agent.exists():
        ask.error(f"there is no trained agent yet. Train one first: python train.py {args.game}")

    brain = PPO.load(agent)
    games = open_games(args.game, copies=args.games)
    try:
        if args.game in TEAM_GAMES:
            opponents = {"random buttons": lambda pictures: random_buttons(games)}
            if args.game == "doom-2v2-talk" and (args.runs / "doom-2v2" / "agent.zip").exists():
                silent = PPO.load(args.runs / "doom-2v2" / "agent.zip")
                # This team only chooses buttons. Word 0 means that it stays quiet.
                opponents["doom-2v2, which cannot talk"] = lambda pictures: np.stack(
                    [silent.predict(pictures)[0], np.zeros(games.num_envs, int)], axis=1)
            for name, rivals in opponents.items():
                points = play_off(games, brain, rivals)
                won, drawn, lost = (points > 0).sum(), (points == 0).sum(), (points < 0).sum()
                print(f"{args.game} against {name}: {won} won, {drawn} drawn, {lost} lost, "
                      f"{points.mean():+.1f} points per match")
        else:
            trained = one_try_each(games, lambda pictures: brain.predict(pictures)[0])
            # Atari games only start over after a real game over. So open new ones, or random buttons would
            # carry on with the agent's points.
            games.close()
            games = open_games(args.game, copies=args.games)
            chance = one_try_each(games, lambda pictures: random_buttons(games))
            print(f"{args.game}: {trained.mean():.1f} points on average over {args.games} tries, "
                  f"against {chance.mean():.1f} for random buttons")
    finally:
        games.close()


if __name__ == "__main__":
    main()
