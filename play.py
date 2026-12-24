"""Play 2v2 Doom yourself: you and a trained teammate (red) against two trained rivals (blue).

    python play.py doom-2v2-talk
"""
import argparse
import signal
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecFrameStack

from games import TEAM_GAMES

HOW_TO_PLAY = """
  Walk and turn    arrow keys, or W A S D to walk and step sideways
  Shoot            Ctrl or space
  Talk             hold 1 to 7 (only in doom-2v2-talk). Your teammate's words show up in the top left corner.
  Stop             close the window, or press Ctrl+C here

You are on the red team. A match lasts one minute, and the next one starts by itself.
Nobody knows what the words mean. The agents made them up, so watch what your teammate does.
"""


def main():
    ask = argparse.ArgumentParser(description=__doc__ + HOW_TO_PLAY, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("game", choices=[name for name in TEAM_GAMES if name.startswith("doom")])
    ask.add_argument("--runs", type=Path, default=Path("runs"))
    args = ask.parse_args()
    agent = args.runs / args.game / "agent.zip"
    if not agent.exists():
        ask.error(f"there is no trained team yet. Train one first: python train.py {args.game}")

    print(HOW_TO_PLAY)
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # "kill" works like Ctrl+C, so it also closes the game
    brain = PPO.load(agent)
    match = TEAM_GAMES[args.game](matches=1, person=True)
    games = VecFrameStack(match, 4)
    try:
        pictures, lead = games.reset(), 0
        while True:
            pictures, points, over, _ = games.step(brain.predict(pictures)[0])
            lead = round(lead + points[0], 2)
            if over[0]:
                result = "You won" if lead > 0 else "You lost" if lead < 0 else "It is a draw"
                print(f"{result}: {lead:+.1f} points")
                match.players[0].send_game_command(f'echo "{result}: {lead:+.1f} points"')
                lead = 0
    except (RuntimeError, KeyboardInterrupt):  # the window was closed, or Ctrl+C
        print("Thanks for playing!")
    finally:
        games.close()


if __name__ == "__main__":
    main()
