"""Train an agent on any game.

    python train.py doom-basic
    python train.py pokemon --steps 5_000_000 --copies 16
    python train.py pong --resume

The agent is saved every 50,000 steps, so you can stop with Ctrl+C at any time and resume later.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import VecNormalize

from games import ALL_GAMES, TEAM_GAMES, open_games
from games.past_selves import PastSelves, remember
from games.speaking_lessons import LESSONS

REPORT_EVERY, SAVE_EVERY = 10_000, 50_000


def save(agent, games, folder):
    """Write new files first and then swap them in, so stopping mid-save never leaves a broken agent."""
    agent.save(folder / "new-agent.zip")
    games.save(folder / "new-scale.pkl")  # how big points usually are in this game
    (folder / "new-scale.pkl").replace(folder / "scale.pkl")
    (folder / "new-agent.zip").replace(folder / "agent.zip")


def progress(agent, start, goal, seconds):
    """How training is going, in one line."""
    done = agent.num_timesteps
    scores = [one["r"] for one in agent.ep_info_buffer]
    score = f"average score {np.mean(scores):.1f}" if scores else "no score yet"
    minutes = seconds / 60 * max(0, goal - done) / (done - start)
    return f"{done:,} of {goal:,} steps, {score}, about {minutes:.0f} min left"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("game", choices=ALL_GAMES, metavar="game", help=", ".join(ALL_GAMES))
    parser.add_argument("--steps", type=int, default=1_000_000, help="how long to train, over all copies and players")
    parser.add_argument("--copies", type=int, default=8, help="how many copies of the game to play at once")
    parser.add_argument("--resume", action="store_true", help="carry on from the saved agent")
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="where agents are saved")
    args = parser.parse_args()

    folder = args.runs / args.game
    file = folder / "agent.zip"
    if args.resume and not file.exists():
        parser.error(f"nothing to resume: there is no agent at {file}")
    if file.exists() and not args.resume:
        parser.error(f"{file} already exists. Add --resume to carry on, or rename its folder to start over.")
    games = open_games(args.game, args.copies)
    if args.game in TEAM_GAMES:
        games = PastSelves(games, folder / "past")

    # Pong pays 1 point and Doom pays 100. So points are divided by their usual size in this game, and one step never
    # counts for more than 10 times that.
    if args.resume:
        games = VecNormalize.load(folder / "scale.pkl", games)
        agent = PPO.load(file, env=games)
    else:
        games = VecNormalize(games, norm_obs=False, clip_reward=10)
        # PPO tries things, and then makes whatever earned more points than expected more likely.
        # These are the usual settings for learning from pictures.
        agent = PPO(
            "CnnPolicy",  # a small neural network made for pictures
            games,
            n_steps=128,  # every player does 128 steps, and then the agent learns from all of them,
            batch_size=256,  # 256 at a time,
            n_epochs=4,  # and 4 times over
            learning_rate=2.5e-4,  # how much it changes each time
            clip_range=0.1,  # but no choice gets more than about 10% more or less likely in one go
            gamma=0.99,  # a point counts 1% less for every step it is away, so it looks about 100 steps ahead
            ent_coef=0.01,  # a small bonus for trying different things
            stats_window_size=20,  # the average score is over the last 20 tries
        )
    agent.policy.to(memory_format=torch.channels_last)  # only changes the speed: about 20% faster without a GPU
    agent.set_logger(configure(str(folder / f"log-from-{agent.num_timesteps}"), ["csv"]))

    print(f"Training {args.game}. You get a line every {REPORT_EVERY:,} steps.", flush=True)
    kind = args.game.rpartition("-")[2]
    lessons = LESSONS[kind]() if kind in LESSONS else None
    start, began = agent.num_timesteps, time.time()
    goal = start + args.steps
    try:
        while agent.num_timesteps < goal:
            next_save = min(agent.num_timesteps + SAVE_EVERY, goal)
            while agent.num_timesteps < next_save:
                agent.learn(min(REPORT_EVERY, next_save - agent.num_timesteps), lessons, reset_num_timesteps=False)
                print(progress(agent, start, goal, time.time() - began), flush=True)
            save(agent, games, folder)
            if args.game in TEAM_GAMES:
                remember(agent.policy, agent.num_timesteps, folder / "past")
        print(f"saved {file}")
    except KeyboardInterrupt:
        carry_on = "Add --resume to carry on from the last save." if file.exists() else "There was no save yet."
        sys.exit(f"stopped. {carry_on}")
    finally:
        games.close()


if __name__ == "__main__":
    main()
