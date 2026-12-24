"""Do teammates listen to each other? Swap the word a player hears for one that was said at another moment,
and count how often that changes the next choice of buttons.

    python listen.py doom-2v2-talk

Every trained agent reacts a little to any change in its picture. So if you also trained doom-2v2, which never
heard a word, it is shown the same pictures. Only a clearly higher number than that means that teammates listen.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from games import TEAM_GAMES, open_games
from games.common import WORDS, draw_word, read_word


class Agent:
    """A trained agent that can also tell how likely it is to choose each combination of buttons."""

    def __init__(self, file):
        self.ppo = PPO.load(file)
        self.predict = self.ppo.predict
        self.talks = file.parent.name.endswith("-talk")

    def chances(self, pictures):
        """One row per picture, with the chance of every combination of buttons."""
        result = []
        for start in range(0, len(pictures), 256):
            with torch.no_grad():
                seen, _ = self.ppo.policy.obs_to_tensor(pictures[start : start + 256])
                rows = self.ppo.policy.get_distribution(seen).distribution  # one for each row of buttons
            rows = rows[:-1] if self.talks else rows  # the last row is the word it says
            together = rows[0].probs
            for row in rows[1:]:
                together = (together[:, :, None] * row.probs[:, None, :]).flatten(1)
            result.append(together.cpu().numpy())
        return np.concatenate(result)


def watch(games, agent, steps):
    """Let the agent play, and keep everything the players see."""
    seen, pictures = [], games.reset()
    for _ in range(steps):
        pictures, *_ = games.step(agent.predict(pictures)[0])
        seen.append(pictures)
    return np.concatenate(seen)


def swap_words(seen):
    """The pictures as they were, and the same ones with a different word that was said at another moment."""
    heard = np.array([read_word(picture) for picture in seen])
    swapped = np.random.default_rng(0).permutation(heard)
    changed = heard != swapped
    before, after = seen[changed], seen[changed].copy()
    for picture, word in zip(after, swapped[changed]):
        draw_word(picture[:, :, -1:], word)  # the last of the four pictures is the newest one
    return before, after


def reaction(agent, before, after):
    """How often a different word would have led to different buttons, from 0 to 1."""
    if not len(before):
        return 0.0  # they always say the same thing, so there is nothing to listen to
    change = np.abs(agent.chances(before) - agent.chances(after)).sum(axis=1)
    return change.mean() / 2  # half, because every change counts twice: one choice loses what another one gains


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("game", choices=[name for name in TEAM_GAMES if name.endswith("-talk")])
    parser.add_argument("--steps", type=int, default=150, help="how many steps to watch every player for")
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="where agents are saved")
    args = parser.parse_args()

    file = args.runs / args.game / "agent.zip"
    if not file.exists():
        parser.error(f"there is no trained agent yet. Train one first: python train.py {args.game}")

    agent = Agent(file)
    games = open_games(args.game, copies=4)
    try:
        seen = watch(games, agent, args.steps)
    finally:
        games.close()
    before, after = swap_words(seen)
    print(f"{args.game}: a different word changes the next choice {reaction(agent, before, after):.1%} of the time")

    silent_game = args.game.removesuffix("-talk")
    silent_team = args.runs / silent_game / "agent.zip"
    if silent_team.exists():
        print(f"{silent_game}, which never heard a word: {reaction(Agent(silent_team), before, after):.1%}")
    else:
        print(f"To know if that is a lot, also train the team that cannot talk: python train.py {silent_game}")

    words = np.bincount([read_word(picture) for picture in seen], minlength=WORDS)
    print("how often each word is used:", ", ".join(
        f"{word or 'quiet'} {count / words.sum():.0%}" for word, count in enumerate(words)))


if __name__ == "__main__":
    main()
