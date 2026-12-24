"""Train an agent on any game.

    python train.py doom-basic
    python train.py pokemon --steps 5_000_000 --copies 16
    python train.py pong --resume

The agent is saved every 50,000 steps, so you can stop with Ctrl+C at any time and resume later.
"""
import argparse
import sys
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import VecNormalize

from games import ALL_GAMES, TEAM_GAMES, open_games
from games.past_selves import PastSelves, remember

SAVE_EVERY = 50_000


def save(brain, games, folder):
    """Write new files first and then swap them in, so stopping mid-save never leaves a broken agent."""
    brain.save(folder / "new-agent.zip")
    games.save(folder / "new-scale.pkl")
    (folder / "new-scale.pkl").replace(folder / "scale.pkl")
    (folder / "new-agent.zip").replace(folder / "agent.zip")


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("game", choices=ALL_GAMES)
    ask.add_argument("--steps", type=int, default=1_000_000, help="how many button presses to practise for")
    ask.add_argument("--copies", type=int, default=8, help="how many copies of the game to play at once")
    ask.add_argument("--resume", action="store_true", help="carry on from the saved agent")
    ask.add_argument("--runs", type=Path, default=Path("runs"), help="where agents are saved")
    args = ask.parse_args()

    folder = args.runs / args.game
    agent, scale = folder / "agent.zip", folder / "scale.pkl"
    if args.resume and not agent.exists():
        ask.error(f"nothing to resume: there is no agent at {agent}")
    if agent.exists() and not args.resume:
        ask.error(f"{agent} already exists. Add --resume to carry on, or rename its folder to start over.")
    games = open_games(args.game, args.copies)
    if args.game in TEAM_GAMES:
        games = PastSelves(games, folder / "past")

    # Pong pays 1 point and Doom pays 100, so points are rescaled to a similar size for every game.
    if args.resume:
        games = VecNormalize.load(scale, games)
        brain = PPO.load(agent, env=games)
    else:
        games = VecNormalize(games, norm_obs=False)
        # PPO tries things, then nudges the brain toward whatever earned more than expected.
        # These are the usual settings for learning from pictures. gamma=0.99 means that a point counts 1% less
        # for every press it is away, so the agent looks about 100 presses ahead.
        brain = PPO(
            "CnnPolicy", games, n_steps=128, batch_size=256, n_epochs=4, gamma=0.99,
            learning_rate=2.5e-4, clip_range=0.1, ent_coef=0.01, verbose=1,
        )
    brain.set_logger(configure(str(folder / f"log-from-{brain.num_timesteps}"), ["stdout", "csv"]))

    goal = brain.num_timesteps + args.steps
    try:
        while brain.num_timesteps < goal:
            brain.learn(min(SAVE_EVERY, goal - brain.num_timesteps), reset_num_timesteps=False)
            save(brain, games, folder)
            if args.game in TEAM_GAMES:
                remember(brain.policy, brain.num_timesteps, folder / "past")
        print(f"saved {agent}")
    except KeyboardInterrupt:
        sys.exit("stopped. Add --resume to carry on from the last save." if agent.exists() else "stopped before the first save")
    finally:
        games.close()


if __name__ == "__main__":
    main()
