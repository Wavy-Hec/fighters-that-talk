"""Train an agent on any game.

    python train.py doom-basic
    python train.py pokemon --steps 5_000_000 --copies 48 --learning-rate 0.0001  # needs about 10 GB of memory

The agent is saved every 50,000 steps. You can stop with Ctrl+C at any time, and the same command carries on.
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

from games import ALL_GAMES, TEAM_GAMES, check_buttons, open_games
from games.past_selves import PastSelves, remember
from games.speaking_lessons import LESSONS

REPORT_EVERY, SAVE_EVERY = 10_000, 50_000


def save(agent, games, folder):
    """Replace the old files only once the new ones are complete, so stopping mid-save does not break the agent."""
    agent.save(folder / "new-agent.zip")
    games.save(folder / "new-scale.pkl")  # how big points usually are in this game
    (folder / "new-scale.pkl").replace(folder / "scale.pkl")
    (folder / "new-agent.zip").replace(folder / "agent.zip")


def progress(agent, start, goal, seconds):
    done = agent.num_timesteps
    scores = [info["r"] for info in agent.ep_info_buffer]
    score = f"average score {np.mean(scores):.1f}" if scores else "no score yet"
    minutes = seconds / 60 * max(0, goal - done) / (done - start)
    return f"{done:,} of {goal:,} steps, {score}, about {minutes:.0f} min left"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("game", choices=ALL_GAMES, metavar="game", help=", ".join(ALL_GAMES))
    parser.add_argument("--steps", type=int, default=1_000_000,
                        help="how many steps the agent has in the end, added up over all copies and players")
    parser.add_argument("--copies", type=int, default=8, help="how many copies of the game to play at once")
    parser.add_argument("--learning-rate", type=float, default=0.00025,
                        help="how much the agent changes in each round of learning, usually 0.00025. If it forgets "
                             "what it could do before, try a smaller one, and give it again when you carry on")
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="where agents are saved")
    args = parser.parse_args()

    folder = args.runs / args.game
    file = folder / "agent.zip"
    saved = PPO.load(file) if file.exists() else None
    done = saved.num_timesteps if saved else 0
    if saved and not (folder / "scale.pkl").exists():
        parser.error(f"{file} is a small copy that can only play. Use another folder for --runs.")
    if done >= args.steps:
        print(f"{file} already has {done:,} steps. To train it further, use a larger --steps. To start over, rename "
              f"the folder {folder}.")
        return
    games = open_games(args.game, args.copies, saves=folder / "saves")
    check_buttons(saved, games, file)
    if args.game in TEAM_GAMES:
        games = PastSelves(games, folder / "past")

    # Pong pays 1 point and Doom 100, so points are divided by their usual size and limited to 10 times that.
    if done:
        games = VecNormalize.load(folder / "scale.pkl", games)
        agent = PPO.load(file, env=games, learning_rate=args.learning_rate)
    else:
        games = VecNormalize(games, norm_obs=False, clip_reward=10)
        # The usual settings for learning from pictures.
        agent = PPO(
            "CnnPolicy",
            games,
            n_steps=128,  # of every player, before each round of learning
            batch_size=256,
            n_epochs=4,  # how often a round goes through these steps, one batch at a time
            learning_rate=args.learning_rate,
            clip_range=0.1,  # in one round, a choice gets at most about 10% more or less likely
            gamma=0.99,  # a point counts 1% less for every step it is away
            ent_coef=0.01,  # a small bonus for trying different things
            stats_window_size=20,  # the average score is over the last 20 tries
        )
    agent.policy.to(memory_format=torch.channels_last)  # about 20% faster without a GPU
    agent.set_logger(configure(str(folder / f"log-from-{agent.num_timesteps}"), ["csv"]))

    print(f"Training {args.game}. You get a line every {REPORT_EVERY:,} steps."
          + (f" It carries on from {done:,} steps." if done else ""), flush=True)
    kind = args.game.rpartition("-")[2]
    lessons = LESSONS[kind]() if kind in LESSONS else None
    began = time.time()
    try:
        while agent.num_timesteps < args.steps:
            next_save = min(agent.num_timesteps + SAVE_EVERY, args.steps)
            while agent.num_timesteps < next_save:
                agent.learn(min(REPORT_EVERY, next_save - agent.num_timesteps), lessons, reset_num_timesteps=False)
                print(progress(agent, done, args.steps, time.time() - began), flush=True)
            save(agent, games, folder)
            if args.game in TEAM_GAMES:
                remember(agent.policy, agent.num_timesteps, folder / "past")
        print(f"saved {file}")
    except KeyboardInterrupt:
        hint = "The same command carries on from the last save." if file.exists() else "There was no save yet."
        sys.exit(f"stopped. {hint}")
    finally:
        games.close()


if __name__ == "__main__":
    main()
