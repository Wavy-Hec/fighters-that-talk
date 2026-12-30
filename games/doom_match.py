"""What team_doom.py and crew.py share: Doom matches between a red and a blue team.

Every fighter is a Doom program of its own, and the programs of a match join one local network game. So each of them
keeps a network port open on this computer.
"""
import math
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from pathlib import Path

import cv2
import numpy as np
import vizdoom as vzd

from .arena import WHITE, build_arena, seen_from_above
from .common import TeamGame, shrink
from .doom import BUTTONS, TICS, pressed

# docs/rules.md explains these.
RULES = (
    "-deathmatch +teamplay 1 +teamdamage 0 +sv_infiniteammo 1 +sv_noautoaim 1 +sv_nojump 1 "
    "+sv_forcerespawn 1 +sv_spawnfarthest 1"
)
# Columns 0 to 6 of self.facts, which has a row for every fighter. HEALTH is 0 or less when they are dead, and
# DAMAGECOUNT is the damage they did.
FACTS = ("DAMAGE_TAKEN", "DEATHCOUNT", "HEALTH", "POSITION_X", "POSITION_Y", "ANGLE", "DAMAGECOUNT")
RED, BLUE = (200, 40, 40), (60, 90, 230)


def free_ports(count):
    sockets = [socket.socket(socket.AF_INET, socket.SOCK_DGRAM) for _ in range(count)]
    for sock in sockets:
        sock.bind(("127.0.0.1", 0))
    ports = [sock.getsockname()[1] for sock in sockets]
    for sock in sockets:
        sock.close()
    return ports


@contextmanager
def redirect_terminal(log):
    """Programs that start in here write to a log file and cannot use the terminal. Doom prints hundreds of lines, and
    when four start at once, the terminal often no longer shows what you type."""
    terminal = [os.dup(stream) for stream in range(3)]  # stdin, stdout and stderr
    null, file = os.open(os.devnull, os.O_RDONLY), os.open(log, os.O_CREAT | os.O_WRONLY | os.O_APPEND)
    try:
        for stream, new in enumerate((null, file, file)):
            os.dup2(new, stream)
        yield
    finally:
        for stream, old in enumerate(terminal):
            os.dup2(old, stream)
        for stream in (*terminal, null, file):
            os.close(stream)


def earned(before, after, fighters_per_match):
    """What the red and the blue team of every match have earned from the damage and the deaths of their rivals."""
    damage, deaths = (after - before)[:, :2].T
    harm = (damage / 100 + deaths).reshape(-1, fighters_per_match)
    return harm[:, 1::2].sum(axis=1), harm[:, ::2].sum(axis=1)


def team_points(before, after, fighters_per_match):
    """Points for every player: what their team has earned, minus what the rivals have earned."""
    red, blue = earned(before, after, fighters_per_match)
    return np.stack([red - blue, blue - red] * 2, axis=1).reshape(-1).astype(np.float32)


def own_points(before, after):
    """What players learn from: the damage that their own fighter does. The points of the team teach much more slowly,
    and when being hit cost points, some teams learned to hide."""
    return ((after - before)[:, 6] / 100).astype(np.float32)


def turn_to(fighter, place):
    """How many degrees a fighter has to turn to look at a place. To the left is positive."""
    direction = math.degrees(math.atan2(place[1] - fighter[4], place[0] - fighter[3]))
    return (direction - fighter[5] + 180) % 360 - 180


class DoomMatches(TeamGame):
    """Players 0 and 2 are the red team, 1 and 3 the blue team, and the next match has players 4 to 7. A match has two
    or four fighters, and those with even numbers are red.

    Each game adds _press_buttons, _look (the pictures of all players), sights and get_images."""

    patience = 60  # a match that gives no answer for this many seconds is frozen

    def __init__(self, matches, fighters_per_match, arena, choices, seconds=60, smooth=False):
        super().__init__(matches, choices)
        self.fighters_per_match, self.arena = fighters_per_match, arena
        self.fighters = range(matches * fighters_per_match)
        match, player = np.divmod(np.arange(self.num_envs), 4)
        self.fighter_of = match * fighters_per_match + player % fighters_per_match  # whose buttons each player presses
        self.length = int(seconds * 35 / TICS)  # in steps
        self.smooth = smooth
        self.first_seed = np.random.randint(2**30)  # so that fighters appear at other places every time
        self.thread_name = f"doom-{id(self)}"
        self.folder = tempfile.TemporaryDirectory()
        self.log = Path(self.folder.name) / "doom.log"
        self.map = build_arena(arena, Path(self.folder.name) / "arena.wad")
        for attempt in range(3):
            self.ports = free_ports(matches)
            self.threads = ThreadPoolExecutor(len(self.fighters), self.thread_name)
            try:
                with redirect_terminal(self.log):
                    self.programs = self._everyone(self._join)
                break
            except RuntimeError:  # another program can take a port just before Doom does
                if attempt == 2:
                    raise
        # Names and teams have to wait until all programs have joined. Before that, Doom can mix them up on a busy
        # computer, and then a hit counts in one program but not in another.
        for f, doom in enumerate(self.programs):
            doom.send_game_command(f"name Player{f % fighters_per_match}")
            doom.send_game_command(f"team {1 - f % 2}")  # in Doom, red is 1 and blue is 0

    def _settings(self, f):
        match, number = divmod(f, self.fighters_per_match)
        doom = vzd.DoomGame()
        doom.set_doom_scenario_path(str(self.map))
        doom.set_doom_map("map01")
        doom.set_doom_config_path(str(Path(self.folder.name) / f"{f}.ini"))  # or they would all share one file
        doom.set_seed(self.first_seed + match)
        doom.set_mode(vzd.Mode.PLAYER)  # Doom waits for the agent
        doom.set_window_visible(False)
        doom.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
        doom.set_screen_format(vzd.ScreenFormat.RGB24)
        doom.set_render_hud(False)
        doom.set_labels_buffer_enabled(True)  # says which pixels show a fighter
        doom.set_available_buttons([getattr(vzd.Button, name) for name in BUTTONS])
        doom.set_available_game_variables([getattr(vzd.GameVariable, name) for name in FACTS])
        doom.add_game_args(f"-host {self.fighters_per_match} {RULES}" if number == 0 else "-join 127.0.0.1")
        doom.add_game_args(f"-port {self.ports[match]}")
        return doom

    def _join(self, f):
        doom = self._settings(f)
        doom.init()
        return doom

    def _everyone(self, job):
        """Do a job for all fighters at once, because the programs of a match wait for each other."""
        try:
            jobs = [self.threads.submit(job, f) for f in self.fighters]
            return [self._answer(future) for future in jobs]
        except KeyboardInterrupt:
            self._stop_threads()
            raise
        except (TimeoutError, vzd.ViZDoomUnexpectedExitException, vzd.ViZDoomErrorException) as problem:
            self._stop_threads()
            last_lines = "\n".join(self.log.read_text(errors="replace").splitlines()[-3:])
            advice = "Type the same command again. A training carries on from its last save."
            raise RuntimeError(f"A Doom match froze or crashed. {problem}\n{last_lines}\n{advice}") from problem

    def _answer(self, future):
        """Wait for a job, but wake up every second. The system can hand Ctrl+C to one of the other threads, and Python
        only notices it once this one is awake."""
        for _ in range(self.patience - 1):
            with suppress(TimeoutError):
                return future.result(timeout=1)
        return future.result(timeout=1)

    def _stop_threads(self):
        """Wait until all threads have ended, also one that was just starting when Ctrl+C came. If that takes more than
        half a second, kill the Doom programs on our ports, because asking a frozen one to close would freeze this
        program too."""
        self.threads.shutdown(wait=False, cancel_futures=True)
        last_time = time.time()
        while any(thread.name.startswith(self.thread_name) for thread in threading.enumerate()):
            time.sleep(0.01)
            if time.time() > last_time + 0.5:
                last_time = time.time()
                for port in self.ports:
                    subprocess.run(["pkill", "-KILL", "-f", f"vizdoom.*-port {port}( |$)"])

    def reset(self):
        self._check_kills()
        self._restart()
        self.steps = 0
        self.words[:] = 0
        pictures = self._look()
        self.at_the_start = self.facts
        return pictures

    def _check_kills(self):
        counts = [getattr(vzd.GameVariable, f"PLAYER{n}_FRAGCOUNT") for n in range(1, self.fighters_per_match + 1)]
        kills = [[doom.get_game_variable(count) for count in counts] for doom in self.programs]
        if any(kills[f] != kills[f - f % self.fighters_per_match] for f in self.fighters):
            print("Warning: the Doom programs of a match disagree about the kills. Its score is not reliable.",
                  file=sys.stderr)

    def _restart(self):
        for doom in self.programs:
            doom.set_action([False] * len(BUTTONS))  # let go of the buttons from the last match
        self._everyone(lambda f: self.programs[f].new_episode())
        # If two start on the same spot, one of them dies. Wait until it is back.
        while any(doom.is_player_dead() for doom in self.programs):
            self._everyone(lambda f: self.programs[f].advance_action(1, True))

    def step_wait(self):
        before = self.facts
        self._press_buttons()
        self._play()
        pictures = self._look()
        points = team_points(before, self.facts, self.fighters_per_match)
        self.own_points = own_points(before, self.facts)[self.fighter_of]

        self.steps += 1
        over = self.steps == self.length
        infos = [{} for _ in range(self.num_envs)]
        if over:
            for info, picture in zip(infos, pictures):  # the trainer has to know that only the time was up
                info.update({"terminal_observation": picture, "TimeLimit.truncated": True})
            pictures = self.reset()
        return pictures, points, np.full(self.num_envs, over), infos

    def _press(self, f, choices):
        self.programs[f].set_action(pressed(choices))

    def _play(self):
        """Play the 4 tics of a step one by one, because a match freezes if a program does several at a time."""
        self.frames = []
        for tic in range(TICS):
            draw = self.smooth or tic == TICS - 1  # drawing is slow, and only films need every tic
            self._everyone(lambda f: self.programs[f].advance_action(1, draw))
            if self.smooth:
                self._read()
                self.frames += self.get_images()[:1]

    def _read(self):
        self.states = [doom.get_state() for doom in self.programs]
        self.facts = np.array([state.game_variables for state in self.states])

    def _in_view(self, f):
        """Every living fighter that f sees, with Doom's label, which says where it is on the screen."""
        first = f - f % self.fighters_per_match
        health, x, y = self.facts[first : first + self.fighters_per_match, 2:5].T
        seen = []
        for label in self.states[f].labels:
            if label.object_category == "Player":  # not a dead body, and not their own gun
                # Doom does not say which one it is, and draws it a little behind where it really is. So take the
                # closest one. No fighter moves more than 33 in one step.
                distance = np.maximum(abs(x - label.object_position_x), abs(y - label.object_position_y))
                distance[health <= 0] = np.inf
                distance[f % self.fighters_per_match] = np.inf
                if distance.min() < 40:
                    seen.append((first + distance.argmin(), label))
        return seen

    def _rivals_in_view(self, f):
        return [(other, label) for other, label in self._in_view(f) if other % 2 != f % 2]

    def _sight(self, f):
        """Where fighter f sees the nearest rival, as a number from SIGHTS."""
        rivals = [label for _, label in self._rivals_in_view(f)]
        if not rivals:
            return 0
        nearest = max(rivals, key=lambda label: label.width)
        across = (nearest.x + nearest.width / 2) / self.states[f].screen_buffer.shape[1]  # from 0 to 1
        return 1 if across < 3 / 8 else 2 if across <= 5 / 8 else 3

    def _view(self, f):
        """What fighter f sees. Rivals are painted white and the teammate black: red and blue look alike in grey."""
        view = self.states[f].screen_buffer.copy()
        for other, label in self._in_view(f):
            view[self.states[f].labels_buffer == label.value] = 0 if other % 2 == f % 2 else 255
        return shrink(view)

    def points_so_far(self, match):
        red, blue = earned(self.at_the_start, self.facts, self.fighters_per_match)
        return round(red[match], 2), round(blue[match], 2)

    def _map(self, match, arrows=()):
        """The match from above, with the points and the time left."""
        first = match * self.fighters_per_match
        dots = [(self.facts[f, 3:6], BLUE if f % 2 else RED)
                for f in range(first, first + self.fighters_per_match) if self.facts[f, 2] > 0]
        picture = seen_from_above(self.arena, 320, dots, arrows)
        red, blue = self.points_so_far(match)
        seconds = (self.length - self.steps) * TICS // 35
        points, clock = f"red {red:.2f}   blue {blue:.2f}", f"{seconds // 60}:{seconds % 60:02}"
        for text, x in ((points, 8), (clock, 276)):
            cv2.putText(picture, text, (x, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
        return picture

    def close(self):
        self._stop_threads()  # after Ctrl+C a step can still be going on, and closing Doom then would crash Python
        for doom in self.programs:
            doom.close()
        self.folder.cleanup()
