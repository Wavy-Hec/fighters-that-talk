"""Every game in the project, by the name you type on the command line."""
import signal
from contextlib import suppress
from functools import partial

from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecFrameStack, VecMonitor

from . import atari, doom, pokemon
from .team_doom import TeamDoom
from .team_pong import TeamPong

SOLO_GAMES = {
    **{name: partial(atari.make, title) for name, title in atari.TITLES.items()},
    **{name: partial(doom.make, level) for name, level in doom.LEVELS.items()},
    "pokemon": pokemon.make,
}
TEAM_GAMES = {
    "pong-2v2": TeamPong,
    "pong-2v2-talk": partial(TeamPong, talk=True),
    "doom-2v2": TeamDoom,
    "doom-2v2-talk": partial(TeamDoom, talk=True),
}
ALL_GAMES = [*SOLO_GAMES, *TEAM_GAMES]


class Copies(SubprocVecEnv):
    """Copies of a solo game, each in its own process."""

    def close(self):
        """Ask every copy to stop, without waiting for its last move. Ctrl+C also reaches the copies, and a copy
        can crash, so some of them may be gone already."""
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
    extra = {"smooth": True} if filming and name.startswith("doom") else {}  # draw every tic, for nicer GIFs
    if name in TEAM_GAMES:
        games = VecMonitor(TEAM_GAMES[name](matches=copies, **extra))
    elif filming:
        games = DummyVecEnv([partial(SOLO_GAMES[name], **extra)] * copies)
    else:
        games = Copies([SOLO_GAMES[name]] * copies)
    return VecFrameStack(games, 4)
