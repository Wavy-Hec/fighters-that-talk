"""Do teammates listen to each other, and what do their words mean?

    python listen.py doom-2v2-talk

To see if they listen, it swaps the word a player hears for one from another moment, and counts how often that changes
the next choice of buttons. Every trained agent reacts a little to any change in its picture, and more the longer it has
trained. So the silent team from doom-2v2 or pong-2v2, which never hears anything, is shown the same pictures. Only a
clearly higher number than that means that teammates listen. In doom-2v2-ping it does the same with pings.

To see what a word means, it counts where players see a rival when they say it, or the ball in Pong. It also saves
words.png in runs/: what is different on the screen when a player says each word.

These are your own teams if you have trained them, or else the ones that come with the project.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from stable_baselines3 import PPO

from games import TEAM_GAMES, find_agent, open_games
from games.common import SIGHTS, WORDS, draw_word, read_word

SAYS = {"talk": ["quiet", *"1234567"], "ping": ["quiet", "ping"]}  # what a player can say in each kind of game
RARE = 0.005  # whatever has a smaller share than this is left out, because it would be shown as 0%


class Agent:
    """A trained agent that can also tell how likely it is to choose each combination of buttons."""

    def __init__(self, file):
        self.ppo = PPO.load(file)
        self.predict = self.ppo.predict
        self.talks = file.parent.name.split("-")[-1] in SAYS

    def chances(self, pictures):
        """One row per picture, with the chance of every combination of buttons."""
        result = []
        for start in range(0, len(pictures), 256):
            with torch.no_grad():
                seen, _ = self.ppo.policy.obs_to_tensor(pictures[start : start + 256])
                rows = self.ppo.policy.get_distribution(seen).distribution  # one for each row of buttons
            rows = rows[:-1] if self.talks else rows  # the last row is what it says
            together = rows[0].probs
            for row in rows[1:]:
                together = (together[:, :, None] * row.probs[:, None, :]).flatten(1)
            result.append(together.cpu().numpy())
        return np.concatenate(result)


def watch(games, agent, steps):
    """Let the agent play. Keep all pictures, where the players see a rival or the ball in them, and what they say."""
    seen, sights, said, pictures = [], [], [], games.reset()
    for _ in range(steps):
        choices = agent.predict(pictures)[0]
        seen.append(pictures)
        sights.append(games.unwrapped.sights())
        said.append(choices[:, -1])
        pictures, *_ = games.step(choices)
    return np.concatenate(seen), np.concatenate(sights), np.concatenate(said)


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


def meaning(sights, said, word):
    """Where players see a rival or the ball when they say this word, the most common place first."""
    shares = np.bincount(sights[said == word], minlength=len(SIGHTS)) / (said == word).sum()
    common = [place for place in np.argsort(-shares) if shares[place] >= RARE]
    return ", ".join(f"{shares[place]:.0%} {SIGHTS[place]}" for place in common)


def doubt(counts):
    """How hard it is to guess right: 0 if there is only one answer, and 2 if there are four equally common ones."""
    shares = counts[counts > 0] / counts.sum()
    return -(shares * np.log2(shares)).sum()


def told(sights, said):
    """How much of the doubt about where the rival or the ball is goes away with the word, from 0 to 1."""
    counts = np.zeros((WORDS, len(SIGHTS)))
    np.add.at(counts, (said, sights), 1)
    before = doubt(counts.sum(axis=0))
    after = sum(doubt(row) * row.sum() for row in counts if row.any()) / len(said)
    return 1 - after / before if before else 0


def dictionary(seen, said, words):
    """One tile for every word. It is light where the screen is lighter than usual when a player says that word, and
    dark where it is darker."""
    now = seen[:, :, :, -1].astype(np.float32)
    tiles = np.zeros((words, 84, 84), np.float32)
    for word in range(words):
        if (said == word).mean() >= RARE:
            tiles[word] = now[said == word].mean(axis=0) - now.mean(axis=0)
    return np.clip(128 + 6 * tiles, 0, 255).astype(np.uint8)


def draw(tiles, labels):
    """All tiles in rows of four, each with its label above it."""
    large = []
    for label, tile in zip(labels, tiles):
        strip = np.zeros((40, 252), np.uint8)
        cv2.putText(strip, label, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2)
        large.append(np.vstack([strip, cv2.resize(tile, (252, 252), interpolation=cv2.INTER_CUBIC)]))
    return Image.fromarray(np.vstack([np.hstack(large[start : start + 4]) for start in range(0, len(large), 4)]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("game", choices=[name for name in TEAM_GAMES if name.split("-")[-1] in SAYS])
    parser.add_argument("--steps", type=int, default=500, help="how many steps to watch every player for")
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="where agents are saved")
    args = parser.parse_args()

    file, whose = find_agent(args.runs, args.game)
    print(f"This is {whose}")
    agent = Agent(file)
    games = open_games(args.game, copies=4)
    try:
        seen, sights, said = watch(games, agent, args.steps)
    finally:
        games.close()
    before, after = swap_words(seen)
    silent_game, _, kind = args.game.rpartition("-")
    word = "ping" if kind == "ping" else "word"
    print(f"{args.game}: a different {word} changes the next choice {reaction(agent, before, after):.1%} of the time")
    silent = file.parent.parent / silent_game / "agent.zip"
    if silent.exists():
        print(f"{silent_game}, which never hears anything: {reaction(Agent(silent), before, after):.1%}")
    else:
        print(f"To know if that is a lot, also train the silent team for as many steps: python train.py {silent_game}")

    shares = np.bincount(said, minlength=len(SAYS[kind])) / len(said)
    labels = [f"{name} ({share:.0%})" for name, share in zip(SAYS[kind], shares)]
    thing = "the ball then (their own side is on the right)" if args.game.startswith("pong") else "a rival then"
    print(f"what they say, and where they see {thing}:")
    for number in np.flatnonzero(shares >= RARE):
        print(f"  {labels[number]}: {meaning(sights, said, number)}")
    print(f"a {word} tells {told(sights, said):.0%} of that (0% is nothing, and 100% is everything)")
    out = args.runs / args.game / "words.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    draw(dictionary(seen, said, len(labels)), labels).save(out)
    print(f"saved {out}: what is different on the screen when they say it")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("stopped")
