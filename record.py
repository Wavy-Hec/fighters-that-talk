"""Film a game as a GIF. Uses your trained agent if there is one, otherwise random buttons.

    python record.py doom-basic
    python record.py pokemon --seconds 20
"""
import argparse
from pathlib import Path

from PIL import Image
from stable_baselines3 import PPO
from stable_baselines3.common.utils import set_random_seed

from games import ALL_GAMES, open_games

# (keep every n-th frame, milliseconds each one stays on screen). Pokemon plays at 10x speed.
TEMPO = {"doom": (3, 86), "pokemon": (2, 80)}


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("game", choices=ALL_GAMES)
    ask.add_argument("--seconds", type=float, default=8)
    ask.add_argument("--seed", type=int, default=0)
    ask.add_argument("--runs", type=Path, default=Path("runs"))
    ask.add_argument("--out", type=Path, help="default: gifs/<game>.gif")
    args = ask.parse_args()

    set_random_seed(args.seed)
    games = open_games(args.game, copies=1, filming=True)
    games.seed(args.seed), games.action_space.seed(args.seed)
    agent = args.runs / args.game / "agent.zip"
    brain = PPO.load(agent) if agent.exists() else None

    keep, pause = TEMPO.get(args.game.split("-")[0], (1, 67))
    frames, pictures = [], games.reset()
    while len(frames) * pause / keep < args.seconds * 1000:
        if brain:
            buttons, _ = brain.predict(pictures)
        else:
            buttons = [games.action_space.sample() for _ in range(games.num_envs)]
        pictures, *_ = games.step(buttons)
        # Doom hands over every frame it drew; the other games just show their current screen.
        frames += games.get_attr("frames")[0] if games.has_attr("frames") else [games.render("rgb_array")]
    games.close()

    size = (320, round(320 * frames[0].shape[0] / frames[0].shape[1]))
    film = [Image.fromarray(frame).resize(size, Image.Resampling.NEAREST) for frame in frames[::keep]]
    out = args.out or Path("gifs") / f"{args.game}.gif"
    out.parent.mkdir(parents=True, exist_ok=True)
    film[0].save(out, save_all=True, append_images=film[1:], duration=pause, loop=0, optimize=True)
    who = f"trained agent ({brain.num_timesteps:,} steps)" if brain else "random buttons"
    print(f"saved {out}: {who}, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
