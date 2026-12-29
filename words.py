"""Find out what the words of a team mean, and if teammates listen to them.

    python words.py doom-crew-talk

This watches a few matches of your own team if you have trained one, or else of the one that comes with the project.
For every word, it prints where the speaker sees a rival, or in Pong the ball, and what their teammate presses right
after hearing it. It also saves words.png in runs/, which shows how the speaker's screen differs for each word.

In Pong, this does not show if they listen, because players also see the ball themselves. versus.py does.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from stable_baselines3 import PPO

from games import TEAM_GAMES, check_buttons, find_agent, open_games
from games.common import SIGHTS, WORDS

RARE = 0.005  # smaller shares are left out, because they would be shown as 0%


def watch(games, agent, steps):
    """Let the agent play. Returns what every speaker sees and says, and what every listener hears and presses."""
    seen, sights, said, heard, pressed = [], [], [], [], []
    pictures = games.reset()
    listeners = [player for player in range(games.num_envs) if games.unwrapped.listens(player)]
    for _ in range(steps):
        choices = agent.predict(pictures)[0]
        sight = games.unwrapped.sights()
        speakers = sight >= 0  # it is -1 for gunners
        seen.append(pictures[speakers, :, :, -1])  # the newest of the 4 pictures
        sights.append(sight[speakers])
        said.append(choices[speakers, -1])
        heard.append([games.unwrapped.heard_by(player) for player in listeners])
        pressed.append(choices[listeners])
        pictures, *_ = games.step(choices)
    return [np.concatenate(one) for one in (seen, sights, said, heard, pressed)]


def meaning(sights):
    """Where players see the rival or the ball, the most common place first."""
    shares = np.bincount(sights, minlength=len(SIGHTS)) / len(sights)
    return ", ".join(f"{shares[place]:.0%} {SIGHTS[place]}" for place in np.argsort(-shares) if shares[place] >= RARE)


def reaction(pressed, reactions):
    """How often players press each of these buttons."""
    return ", ".join(f"{name} {(pressed[:, row] == choice).mean():.0%}" for name, (row, choice) in reactions.items())


def entropy(sights):
    """How hard it is to guess a sight, in bits: 0 if they are all the same, and 2 if all four are equally common."""
    counts = np.bincount(sights)
    shares = counts[counts > 0] / len(sights)
    return -(shares * np.log2(shares)).sum()


def told(sights, said):
    """How much a word tells about the sight, from 0 to 1: their mutual information divided by the sight's entropy."""
    before = entropy(sights)
    after = sum(entropy(sights[said == word]) * (said == word).mean() for word in np.unique(said))
    return 1 - after / before if before else 0


def tile(seen, said, word):
    """What is different on the screen when players say this word: light is lighter than usual, and dark is darker."""
    difference = seen[said == word].mean(axis=0) - seen.mean(axis=0)
    return np.clip(128 + 6 * difference, 0, 255).astype(np.uint8)


def draw(tiles, labels):
    """All tiles next to each other, each with its label above it."""
    large = []
    for picture, label in zip(tiles, labels):
        strip = np.zeros((40, 252), np.uint8)
        cv2.putText(strip, label, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2)
        large.append(np.vstack([strip, cv2.resize(picture, (252, 252), interpolation=cv2.INTER_CUBIC)]))
    return Image.fromarray(np.hstack(large))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("game", choices=[name for name in TEAM_GAMES if name.endswith("-talk")])
    parser.add_argument("--steps", type=int, default=500, help="how many steps to watch every player for")
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="where agents are saved")
    args = parser.parse_args()

    file, whose = find_agent(args.runs, args.game)
    print(f"This is {whose}")
    agent = PPO.load(file)
    games = open_games(args.game, copies=4)
    check_buttons(agent, games, file)
    try:
        seen, sights, said, heard, pressed = watch(games, agent, args.steps)
    finally:
        games.close()

    shares = np.bincount(said, minlength=WORDS) / len(said)
    labels = {word: f"{word or 'quiet'} ({share:.0%})" for word, share in enumerate(shares) if share >= RARE}
    target = "the ball then (their own side is on the right)" if args.game.startswith("pong") else "a rival then"
    print(f"what they say, where they see {target}, and what their teammate does:")
    for word, label in labels.items():
        line = f"  {label}: {meaning(sights[said == word])}"
        pressed_after = pressed[heard == word]
        if len(pressed_after):
            line += f" | {reaction(pressed_after, games.unwrapped.reactions)}"
        print(line)
    print(f"a word tells {told(sights, said):.0%} of where they see it")
    out = args.runs / args.game / "words.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    draw([tile(seen, said, word) for word in labels], [str(word or "quiet") for word in labels]).save(out)
    print(f"saved {out}: what is different on the screen when they say it")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("stopped")
