"""See how good an agent really is, compared with pressing random buttons.

    python versus.py pokemon
    python versus.py doom-2v2-talk

In a solo game both play on their own and you get their average scores. In a 1v1 or 2v2 game they play each other, and
your agent also plays the one that comes with the project, if there is one.
A team that hears words, pings or directions also plays against itself, with the other side misled: those players
hear what is meant for players in another match. Both sides hear equally much, so that shows if the team uses what it
hears. If you have also trained the version where nobody hears anything, doom-2v2 or pong-2v2, the team plays that
silent team too.
"""
import argparse
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from games import ALL_GAMES, INCLUDED, TEAM_GAMES, check_buttons, open_games


def play(games, choose):
    """Everybody plays one try or match. Returns the score of every player."""
    scores, pictures = np.full(games.num_envs, np.nan), games.reset()
    while np.isnan(scores).any():
        pictures, _, _, infos = games.step(choose(pictures))
        for player, info in enumerate(infos):
            if "episode" in info and np.isnan(scores[player]):  # the next try starts by itself, but does not count
                scores[player] = info["episode"]["r"]
    return scores.round(2)  # without rounding, a draw can come out as 0.000000004


def play_against(games, agent, rivals):
    """The agent plays one team in every match and the rivals play the other. Returns the agent's score per match."""
    # The agent takes turns: in 2v2, it plays players 0 and 2 in the first match, 1 and 3 in the next, and so on.
    matches = np.arange(games.num_envs).reshape(-1, games.players_per_match)
    ours = np.array([match[n % 2 :: 2] for n, match in enumerate(matches)])

    def choose(pictures):
        choices = rivals(pictures)
        choices[ours] = agent.predict(pictures)[0][ours]
        return choices

    return play(games, choose)[ours[:, 0]]  # teammates have the same score


def misled(agent):
    """The same team, but its players hear what the same players in the next match hear."""

    def choose(pictures):
        pictures = pictures.copy()
        pictures[:, :8] = np.roll(pictures[:, :8], -4, axis=0)  # the strip where words appear, from 4 players on
        return agent.predict(pictures)[0]

    return choose


def silent_team(file, games):
    """The team that never heard anything in its training. So here it hears nothing either, and says nothing."""
    agent = PPO.load(file)

    def choose(pictures):
        pictures = pictures.copy()
        pictures[:, :8] = 0  # the strip where words appear
        markers = pictures[:, 8:12]
        markers[markers == 128] = 0  # in 2v2 Doom, only teams with words see the grey marker
        buttons = agent.predict(pictures)[0]
        says_nothing = np.zeros((games.num_envs, games.action_space.shape[0] - buttons.shape[1]), int)
        return np.hstack([buttons, says_nothing])

    return choose


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("game", choices=ALL_GAMES, metavar="game", help=", ".join(ALL_GAMES))
    parser.add_argument("--games", type=int, default=8, help="how many tries or matches to play, all at once")
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="where agents are saved")
    args = parser.parse_args()

    file = args.runs / args.game / "agent.zip"
    if not file.exists():
        parser.error(f"there is no trained agent yet. Train one first: python train.py {args.game}")

    agent = PPO.load(file)
    games = open_games(args.game, copies=args.games)
    check_buttons(agent, games, file)

    def random_buttons(pictures):
        return np.array([games.action_space.sample() for _ in pictures])

    try:
        if args.game in TEAM_GAMES:
            rivals = {"random buttons": random_buttons}
            included = INCLUDED / args.game / "agent.zip"
            if included.exists() and included.resolve() != file.resolve():
                rival = PPO.load(included)
                rivals["the included agent"] = lambda pictures: rival.predict(pictures)[0]
            silent_game, _, hears = args.game.rpartition("-")
            if hears in ("talk", "ping", "told"):
                if args.games > 1:
                    rivals["itself, but misled"] = misled(agent)
                silent = args.runs / silent_game / "agent.zip"
                if silent.exists():
                    rivals["the silent team"] = silent_team(silent, games)
            for name, choose in rivals.items():
                scores = play_against(games, agent, choose)
                won, drawn, lost = (scores > 0).sum(), (scores == 0).sum(), (scores < 0).sum()
                print(f"{args.game} against {name}: {won} won, {drawn} drawn, {lost} lost, "
                      f"{scores.mean():+.1f} points per match", flush=True)
        else:
            trained = play(games, lambda pictures: agent.predict(pictures)[0])
            # Atari games only start over after a real game over. So open new ones, or random buttons would
            # carry on with the agent's points.
            games.close()
            games = open_games(args.game, copies=args.games)
            chance = play(games, random_buttons)
            print(f"{args.game}: {trained.mean():.1f} points on average over {args.games} tries, "
                  f"against {chance.mean():.1f} for random buttons")
    finally:
        games.close()


if __name__ == "__main__":
    main()
