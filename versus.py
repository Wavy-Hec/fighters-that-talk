"""Compare an agent with random buttons and with the agent that comes with the project.

    python versus.py pokemon
    python versus.py doom-crew-talk

In a solo game they all play on their own and you get their average scores. In a match, your agent plays against the
others. If you have not trained one, this scores the agent that comes with the project.

A team that talks also plays against itself, with the other side misled: it hears the words of another match. If that
side loses more often, the team uses what it hears. A team that pings plays against itself without pings instead. Both
also play the silent team from the same folder, if there is one: for doom-crew-talk, that is doom-crew.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from games import ALL_GAMES, INCLUDED, TEAM_GAMES, check_buttons, find_agent, open_games

MISLED = "itself, but misled"


def play(games, choose):
    """Play one try or match in every copy. Returns the score of every player."""
    scores = np.full(games.num_envs, np.nan)
    pictures = games.reset()
    while np.isnan(scores).any():
        pictures, _, _, infos = games.step(choose(pictures))
        for player, info in enumerate(infos):
            if "episode" in info and np.isnan(scores[player]):  # only the first try counts
                scores[player] = info["episode"]["r"]
    return scores.round(2)  # without rounding, a draw can come out as 0.000000004


def play_against(games, agent, rivals, mislead=False):
    """The agent plays one team in every match and the rivals play the other. Returns the agent's score per match."""
    # The agent changes sides from match to match: in 2v2, it plays players 0 and 2 in the first, 1 and 3 in the next.
    matches = np.arange(games.num_envs).reshape(-1, games.players_per_match)
    ours = np.array([match[n % 2 :: 2] for n, match in enumerate(matches)])
    games.unwrapped.misled[np.setdiff1d(matches, ours)] = mislead

    def choose(pictures):
        choices = rivals(pictures)
        choices[ours] = agent.predict(pictures)[0][ours]
        return choices

    return play(games, choose)[ours[:, 0]]  # teammates have the same score


def without_pings(agent, pictures):
    choices = agent.predict(pictures)[0]
    choices[:, -1] = 0
    return choices


def silent_team(agent, pictures):
    """The agent from the silent game has no choice of words, so here it stays quiet."""
    buttons = agent.predict(pictures)[0]
    quiet = np.zeros((len(buttons), 1), int)
    return np.hstack([buttons, quiet])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("game", choices=ALL_GAMES, metavar="game", help=", ".join(ALL_GAMES))
    parser.add_argument("--games", type=int, default=8,
                        help="how many tries or matches to play, all at once. To mislead a team, it takes at least 2")
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="where agents are saved")
    args = parser.parse_args()

    file, whose = find_agent(args.runs, args.game)
    print(f"This is {whose}", flush=True)
    agent = PPO.load(file)
    games = open_games(args.game, copies=args.games)
    check_buttons(agent, games, file)

    rivals = {"random buttons": lambda pictures: np.array([games.action_space.sample() for _ in pictures])}
    included = INCLUDED / args.game / "agent.zip"
    if included.exists() and included.resolve() != file.resolve():
        rival = PPO.load(included)
        rivals["the included agent"] = lambda pictures: rival.predict(pictures)[0]

    try:
        if args.game in TEAM_GAMES:
            silent_game, _, kind = args.game.rpartition("-")
            if kind in ("talk", "ping"):
                if kind == "talk" and args.games > 1:  # misled players hear the next match, so there has to be one
                    rivals[MISLED] = lambda pictures: agent.predict(pictures)[0]
                if kind == "ping":
                    rivals["itself, but without pings"] = lambda pictures: without_pings(agent, pictures)
                silent = file.parent.parent / silent_game / "agent.zip"
                if silent.exists():
                    silent_agent = PPO.load(silent)
                    rivals["the silent team"] = lambda pictures: silent_team(silent_agent, pictures)
            for name, choose in rivals.items():
                scores = play_against(games, agent, choose, mislead=name == MISLED)
                won, drawn, lost = (scores > 0).sum(), (scores == 0).sum(), (scores < 0).sum()
                print(f"{args.game} against {name}: {won} won, {drawn} drawn, {lost} lost, "
                      f"{scores.mean():+.1f} points per match", flush=True)
        else:
            scores = play(games, lambda pictures: agent.predict(pictures)[0])
            others = []
            for name, choose in rivals.items():
                # Atari games keep their score until a real game over, even after reset(). So open new ones.
                games.close()
                games = open_games(args.game, copies=args.games)
                others.append(f"{play(games, choose).mean():.1f} for {name}")
            print(f"{args.game}: {scores.mean():.1f} points on average over {args.games} tries, "
                  f"against {' and '.join(others)}")
    finally:
        games.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("stopped")
