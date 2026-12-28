"""Every game in the project: the name you type, and what starts it."""
import signal
import sys
from contextlib import suppress
from functools import partial
from pathlib import Path

from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecFrameStack, VecMonitor

from . import atari, doom, pokemon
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
    "doom-2v2-talk": partial(TeamDoom, hears="words"),
    "doom-2v2-ping": partial(TeamDoom, hears="pings"),
    "doom-2v2-told": partial(TeamDoom, hears="rivals"),
}
ALL_GAMES = {**SOLO_GAMES, **TEAM_GAMES}
INCLUDED = Path(__file__).parent.parent / "agents"  # the agents that come with the project


class Copies(SubprocVecEnv):
    """Copies of a solo game, each in its own process."""

    def close(self):
        """The usual close() first waits for every copy to finish its step. That fails if one has crashed, and can
        take forever after Ctrl+C. So only tell them all to stop, and skip the ones that are gone already."""
        if not self.closed:
            for copy in self.remotes:
                with suppress(OSError):
                    copy.send(("close", None))
            for process in self.processes:
                process.join()
            self.closed = True


def open_games(name, copies, filming=False):
    """Run several copies of a game at once. The agent sees the last 4 pictures, so it can tell what is moving."""
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # "kill" works like Ctrl+C, so it also closes the games
    if name == "pokemon":
        pokemon.read_game(pokemon.ROM)  # complain now if the game file is missing, before starting the copies
    start = ALL_GAMES[name]
    if filming and name.startswith("doom"):
        start = partial(start, smooth=True)  # draw all of Doom's 35 tics per second, not just every 4th
    if name in TEAM_GAMES:
        games = VecMonitor(start(matches=copies))
    elif filming:
        games = DummyVecEnv([start] * copies)  # in this same process, so it stops together with the script
    else:
        games = Copies([start] * copies)
    return VecFrameStack(games, 4)


def check_buttons(agent, games, file):
    """Stop with a clear message if there is an agent, and it was trained with other buttons than the game has now."""
    if agent and agent.action_space != games.action_space:
        games.close()
        sys.exit(f"{file} was trained with other buttons. To start over, rename the folder {file.parent}.")


def screens(games, agent):
    """Let the agent play for ever, or press random buttons if there is none. Hands over every screen for people."""
    pictures = games.reset()
    while True:
        buttons = agent.predict(pictures)[0] if agent else [games.action_space.sample() for _ in range(games.num_envs)]
        pictures, *_ = games.step(buttons)
        # Doom hands over every frame it drew; the other games just show their current screen.
        yield from games.get_attr("frames")[0] if games.has_attr("frames") else [games.render("rgb_array")]
