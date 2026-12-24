"""Do teammates listen to each other? Swap the word a player hears for one that was said at another moment,
and see how often they would now press a different button.

    python listen.py doom-2v2-talk

Every trained agent reacts a little to any change in its picture, even one that never heard a word. So if you
also trained doom-2v2, that team is shown the same pictures. Only a clearly higher number than theirs means
that teammates listen. Check this before believing that talking helps: agents often learn to ignore each other.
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
                choice = self.ppo.policy.get_distribution(seen).distribution
                button = choice[0] if isinstance(choice, list) else choice  # agents that talk also choose a word
                chances.append(button.probs.cpu().numpy())
        return np.concatenate(chances)


def watch(games, brain, moves):
    """Let the brain play, and keep everything the players see."""
    seen, pictures = [], games.reset()
    for _ in range(moves):
        pictures, *_ = games.step(brain.predict(pictures)[0])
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


def how_much_they_listen(brain, before, after):
    """The share of moves on which a different word would have led to a different button, from 0 to 1."""
    if not len(before):
        return 0.0  # they always say the same thing, so there is nothing to listen to
    return np.abs(brain.button_chances(before) - brain.button_chances(after)).sum(axis=1).mean() / 2


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("game", choices=[name for name in TEAM_GAMES if name.endswith("-talk")])
    ask.add_argument("--moves", type=int, default=150)
    ask.add_argument("--runs", type=Path, default=Path("runs"))
    args = ask.parse_args()

    agent = args.runs / args.game / "agent.zip"
    if not agent.exists():
        ask.error(f"there is no trained agent yet. Train one first: python train.py {args.game}")

    brain = Brain(agent)
    games = open_games(args.game, copies=4)
    try:
        seen = watch(games, brain, args.moves)
    finally:
        games.close()
    pictures = swap_words(seen)
    print(f"{args.game}: a different word changes the next button {how_much_they_listen(brain, *pictures):.1%} of the time")

    quiet_game = args.game.removesuffix("-talk")
    quiet_team = args.runs / quiet_game / "agent.zip"
    if quiet_team.exists():
        print(f"{quiet_game} never heard a word, and scores {how_much_they_listen(Brain(quiet_team), *pictures):.1%}")
    else:
        print(f"To know if that is a lot, also train a team that never hears a word: python train.py {quiet_game}")

    words = np.bincount([read_word(picture) for picture in seen], minlength=WORDS)
    print("how often each word is used:", ", ".join(
        f"{word or 'quiet'} {count / words.sum():.0%}" for word, count in enumerate(words)))


if __name__ == "__main__":
    main()
