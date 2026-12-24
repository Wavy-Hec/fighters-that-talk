"""Do teammates listen to each other? Swap the word a player hears for one that was said at another moment,
and see how often they would now press a different button.

    python listen.py doom-2v2-talk

0% means nobody listens. Do this before believing that talking helps: agents often learn to ignore each other.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from games import TEAM_GAMES, open_games
from games.common import WORDS, draw_word, read_word


class Brain:
    """A trained agent that can also tell how likely it is to press each button."""

    def __init__(self, file):
        self.ppo = PPO.load(file)
        self.predict = self.ppo.predict

    def button_chances(self, pictures):
        chances = []
        for start in range(0, len(pictures), 256):
            with torch.no_grad():
                seen, _ = self.ppo.policy.obs_to_tensor(pictures[start : start + 256])
                button, _ = self.ppo.policy.get_distribution(seen).distribution  # the other one is the word
                chances.append(button.probs.cpu().numpy())
        return np.concatenate(chances)


def watch(games, brain, moves):
    """Let the brain play, and keep everything the players see."""
    seen, pictures = [], games.reset()
    for _ in range(moves):
        pictures, *_ = games.step(brain.predict(pictures)[0])
        seen.append(pictures)
    return np.concatenate(seen)


def how_much_they_listen(games, brain, moves):
    """The share of moves on which a different word would have led to a different button, from 0 to 1."""
    seen = watch(games, brain, moves)
    heard = np.array([read_word(picture) for picture in seen])
    swapped = np.random.default_rng(0).permutation(heard)  # real words, but from other moments
    changed = heard != swapped
    if not changed.any():
        return 0.0  # they always say the same thing, so there is nothing to listen to
    before, after = seen[changed], seen[changed].copy()
    for picture, word in zip(after, swapped[changed]):
        draw_word(picture[:, :, -1:], word)  # the last of the four pictures is the newest one
    return np.abs(brain.button_chances(before) - brain.button_chances(after)).sum(axis=1).mean() / 2


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("game", choices=[name for name in TEAM_GAMES if name.endswith("-talk")])
    ask.add_argument("--moves", type=int, default=150)
    ask.add_argument("--runs", type=Path, default=Path("runs"))
    args = ask.parse_args()

    brain = Brain(args.runs / args.game / "agent.zip")
    games = open_games(args.game, copies=4)
    try:
        share = how_much_they_listen(games, brain, args.moves)
        words = np.bincount([read_word(picture) for picture in watch(games, brain, 30)], minlength=WORDS)
    finally:
        games.close()
    print(f"{args.game}: a different word changes the next button {share:.1%} of the time (0% means nobody listens)")
    print("how often each word is used:", ", ".join(
        f"{word or 'quiet'} {count / words.sum():.0%}" for word, count in enumerate(words)))


if __name__ == "__main__":
    main()
