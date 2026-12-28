"""Watch an agent play in a window.

    python watch.py doom-2v2-talk
    python watch.py pokemon

It is your own agent if you have trained one, or else the one that comes with the project. If there is none, you see
random buttons. Escape stops it.
"""
import argparse
import sys
from pathlib import Path

from stable_baselines3 import PPO

from games import ALL_GAMES, check_buttons, open_games, screens
from play import Window, find_agent

# How many screens to show. Pokemon runs at 10x speed, and in Surround this is always the same number of moves.
PER_SECOND = {"doom": 35, "pokemon": 25, "surround": 6, "atari": 15}


def window_size(game):
    """The shape of the game's screen. Only Atari's is stretched, as it was on a television back then."""
    if game.startswith("doom-2v2"):
        return 480, 720  # a map with four views below it
    if game == "pokemon":
        return 800, 720
    return 800, 600


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("game", choices=ALL_GAMES, metavar="game", help=", ".join(ALL_GAMES))
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="where agents are saved")
    args = parser.parse_args()

    file, whose = find_agent(args.runs, args.game)
    print(f"This is {whose}")
    window = Window(*window_size(args.game))
    games = open_games(args.game, copies=1, filming=True)
    try:
        agent = PPO.load(file) if file else None
        check_buttons(agent, games, file)
        for screen in screens(games, agent):
            window.keys()  # stops the program after Escape
            window.wait(PER_SECOND.get(args.game.split("-")[0], PER_SECOND["atari"]))
            window.draw(screen)
            window.show()
    finally:
        games.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:  # Escape, Ctrl+C, or the window was closed
        print("Thanks for watching!")
    except RuntimeError as problem:  # there is no screen, or Doom froze
        sys.exit(str(problem))
