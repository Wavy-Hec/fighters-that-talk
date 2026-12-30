"""Film an agent as a GIF.

    python record.py doom-basic
    python record.py pokemon --seconds 20

It is your own agent if you have trained one, or else the one that comes with the project. The GIF is saved in runs/,
named after the agent's number of steps.
"""
import argparse
import sys
from itertools import islice
from math import ceil
from pathlib import Path

from PIL import Image
from stable_baselines3 import PPO

from games import ALL_GAMES, check_buttons, find_agent, open_games, screens

# Keep every n-th frame and show it for this many milliseconds. A GIF can only take multiples of 10.
TEMPO = {
    "doom": (3, 90),  # 35 tics per second
    "pokemon": (4, 80),  # a step is 400 milliseconds, so this is 20x speed
    "surround": (1, 160),  # a step is one move, so this is 6 moves per second
    "atari": (1, 70),  # 15 steps per second
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("game", choices=ALL_GAMES, metavar="game", help=", ".join(ALL_GAMES))
    parser.add_argument("--seconds", type=float, default=8, help="how long the GIF is")
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="where agents are saved")
    parser.add_argument("--out", type=Path,
                        help="default: runs/<game>/<steps>-steps.gif, with included- in front if it is not your agent")
    args = parser.parse_args()

    file, whose = find_agent(args.runs, args.game)
    print(f"This is {whose}")
    games = open_games(args.game, copies=1, filming=True)
    agent = PPO.load(file)
    check_buttons(agent, games, file)

    keep, pause = TEMPO.get(args.game.split("-")[0], TEMPO["atari"])
    # In the first 2 seconds, the fighters appear in a bright flash.
    skip = 70 if args.game.startswith(("doom-2v2", "doom-crew")) else 0
    end = skip + ceil(args.seconds * 1000 / pause) * keep
    frames = list(islice(screens(games, agent), skip, end, keep))
    games.close()

    size = (320, round(320 * frames[0].shape[0] / frames[0].shape[1]))
    film = [Image.fromarray(frame).resize(size, Image.Resampling.NEAREST) for frame in frames]
    included = "" if file.parent == args.runs / args.game else "included-"
    out = (args.out or args.runs / args.game / f"{included}{agent.num_timesteps}-steps").with_suffix(".gif")
    out.parent.mkdir(parents=True, exist_ok=True)
    film[0].save(out, save_all=True, append_images=film[1:], duration=pause, loop=0, optimize=True)
    print(f"saved {out}: {agent.num_timesteps:,} steps, {out.stat().st_size / 1e3:,.0f} kB")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("stopped")
