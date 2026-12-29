"""Watch an agent play in a window.

    python watch.py doom-crew-talk
    python watch.py pokemon

It is your own agent if you have trained one, or else the one that comes with the project. Escape stops it.
"""
import argparse
import sys
from pathlib import Path

from stable_baselines3 import PPO

from games import ALL_GAMES, check_buttons, find_agent, open_games, screens
from play import Window

# Screens per second. For Pokemon that is 10x speed, and in Surround every screen is one move.
PER_SECOND = {"doom": 35, "pokemon": 25, "surround": 6, "atari": 15}


def window_size(game):
    """The window has the shape of the game's screen. Atari's is stretched to 4:3, as on a television."""
    if game.startswith("doom-2v2"):
        return 480, 720  # a map with four views below it
    if game.startswith("doom-crew"):
        return 480, 654  # a map with two views and two words below it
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
        agent = PPO.load(file)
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
        print("stopped")
    except RuntimeError as problem:  # there is no screen, or Doom froze
        sys.exit(str(problem))
