"""Every game in the project: the name you type, and what starts it."""
import signal
import sys
from contextlib import suppress
from functools import partial
from pathlib import Path

from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecFrameStack, VecMonitor

from . import atari, doom, pokemon
from .crew import CrewDoom
from .duel import DUELS, Duels
from .team_doom import TeamDoom
from .team_pong import TeamPong

SOLO_GAMES = {
    **{name: partial(atari.make, title) for name, title in atari.TITLES.items()},
    **{name: partial(doom.make, level) for name, level in doom.LEVELS.items()},
    "pokemon": pokemon.make,
}
TEAM_GAMES = {
    **{name: partial(Duels, game=name) for name in DUELS},
    "pong-2v2": TeamPong,
    "pong-2v2-talk": partial(TeamPong, talk=True),
    "doom-2v2": TeamDoom,
    "doom-2v2-ping": partial(TeamDoom, ping=True),
    "doom-crew": CrewDoom,
    "doom-crew-talk": partial(CrewDoom, talk=True),
}
ALL_GAMES = {**SOLO_GAMES, **TEAM_GAMES}
INCLUDED = Path(__file__).parent.parent / "agents"  # a trained agent for every game


class Copies(SubprocVecEnv):
    """Copies of a solo game, each in its own process."""

    def close(self):
        """The usual close() waits for every copy to finish its step. That fails if one has crashed, and can hang after
        Ctrl+C. So only tell them to stop."""
        if not self.closed:
            for copy in self.remotes:
                with suppress(OSError):  # it may be gone already
                    copy.send(("close", None))
            for process in self.processes:
                process.join()
            self.closed = True


def open_games(name, copies, filming=False, saves=None):
    """In training, saves is the folder for the saved games of Pokemon."""
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # "kill" works like Ctrl+C, so it also closes the games
    start = ALL_GAMES[name]
    if name == "pokemon":
        pokemon.read_game(pokemon.ROM)  # check the file now: an error in a copy ends in a long traceback
        start = partial(start, saves=saves)
    if filming and name.startswith("doom"):
        start = partial(start, smooth=True)  # draw all of Doom's 35 tics per second, not just every 4th
    if name in TEAM_GAMES:
        games = VecMonitor(start(matches=copies))
    elif filming:
        games = DummyVecEnv([start] * copies)  # in this same process, so it stops together with the script
    else:
        games = Copies([start] * copies)
    return VecFrameStack(games, 4)  # the last 4 pictures, so the agent can tell what is moving


def find_agent(runs, game):
    """The file of your own agent, or else of the included one, and a text that says which it is."""
    own, included = runs / game / "agent.zip", INCLUDED / game / "agent.zip"
    if own.exists():
        return own, f"the agent in {own.parent}"
    if not included.exists():
        sys.exit(f"There is no agent for {game}. Train one first: python train.py {game}")
    return included, (f"the agent that comes with the project, because there is none in {own.parent}. "
                      f"To train your own, run: python train.py {game}")


def check_buttons(agent, games, file):
    if agent and agent.action_space != games.action_space:
        games.close()
        sys.exit(f"{file} was trained with other buttons. If it is your own, rename its folder. "
                 f"Then train a new one: python train.py {file.parent.name}")


def screens(games, agent):
    """Let the agent play, and yield every screen as people see it."""
    games.set_attr("best_words", getattr(agent, "best_words", ()))  # some screens show what the words mean
    pictures = games.reset()
    while True:
        pictures, *_ = games.step(agent.predict(pictures)[0])
        if games.has_attr("frames"):  # all frames that Doom drew in this step
            yield from games.get_attr("frames")[0]
        else:
            yield games.render("rgb_array")
