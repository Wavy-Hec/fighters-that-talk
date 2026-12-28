"""Film a game as a GIF. Uses your trained agent if there is one, otherwise random buttons.

The film is saved next to the agent, and its name says how many steps the agent had.

    python record.py doom-basic
    python record.py pokemon --seconds 20
"""
import argparse
from itertools import islice
from math import ceil
from pathlib import Path

from PIL import Image
from stable_baselines3 import PPO

from games import ALL_GAMES, check_buttons, open_games, screens

# Keep every n-th frame, and show it for this many milliseconds. A GIF can only count in steps of 10.
TEMPO = {
    "doom": (3, 90),  # 3 of Doom's 35 tics per second
    "pokemon": (2, 80),  # 2 steps of 400 milliseconds, so this is 10x speed
    "surround": (1, 160),  # 1 step, which is one move
    "atari": (1, 70),  # 1 step, which is 4 of Atari's 60 frames per second
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("game", choices=ALL_GAMES, metavar="game", help=", ".join(ALL_GAMES))
    parser.add_argument("--seconds", type=float, default=8, help="how long the GIF is")
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="where agents are saved")
    parser.add_argument("--out", type=Path, help="default: runs/<game>/<steps>-steps.gif")
    args = parser.parse_args()

    games = open_games(args.game, copies=1, filming=True)
    file = args.runs / args.game / "agent.zip"
    agent = PPO.load(file) if file.exists() else None
    check_buttons(agent, games, file)

    keep, pause = TEMPO.get(args.game.split("-")[0], TEMPO["atari"])
    skip = 70 if args.game.startswith("doom-2v2") else 0  # the first 2 seconds: everybody arrives in a bright flash
    length = skip + ceil(args.seconds * 1000 / pause) * keep
    frames = list(islice(screens(games, agent), skip, length, keep))
    games.close()

    size = (320, round(320 * frames[0].shape[0] / frames[0].shape[1]))
    film = [Image.fromarray(frame).resize(size, Image.Resampling.NEAREST) for frame in frames]
    out = args.out or args.runs / args.game / f"{agent.num_timesteps if agent else 0}-steps.gif"
    out.parent.mkdir(parents=True, exist_ok=True)
    film[0].save(out, save_all=True, append_images=film[1:], duration=pause, loop=0, optimize=True)
    who = f"trained agent ({agent.num_timesteps:,} steps)" if agent else "random buttons"
    print(f"saved {out}: {who}, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
