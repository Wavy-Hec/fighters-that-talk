"""2v2 Doom: the red team against the blue team in a small arena, with pistols.

Every player is a Doom program of its own, and the four programs of a match join one local network game. So a
running match keeps four network ports open on this computer.

Each player only sees what is in front of them. With talk=True they can also say one of 7 words with every step, or
stay quiet, and only their teammate hears it. With told=True the code talks to them instead, and always says where
the nearest rival is. That is about the most useful thing to say, so it shows whether talking can help at all.
"""
import math
import os
import socket
import subprocess
import tempfile
import warnings
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import vizdoom as vzd

from .arena import ARENA, build_arena
from .common import TeamGame, draw_word, shrink
from .doom import TICS

# With every step a player makes one choice from each row, or none. So it can walk, turn and shoot at the same time.
CONTROLS = (
    ("MOVE_FORWARD", "MOVE_BACKWARD"),
    ("MOVE_LEFT", "MOVE_RIGHT"),
    ("TURN_LEFT", "TURN_RIGHT"),
    ("ATTACK",),
)
BUTTONS = [button for row in CONTROLS for button in row]
RULES = (
    "-deathmatch +teamplay 1 "  # two teams
    "+teamdamage 0 "  # teammates cannot hurt each other
    "+sv_infiniteammo 1 "  # bullets never run out
    "+sv_noautoaim 1 "  # Doom does not help with aiming
    "+sv_nojump 1 "  # nobody can jump
    "+sv_forcerespawn 1 "  # dead players come back by themselves, after about a second
    "+sv_spawnfarthest 1"  # as far from everybody else as possible
)
FACTS = ("DAMAGE_TAKEN", "DEATHCOUNT", "HEALTH", "POSITION_X", "POSITION_Y", "ANGLE")  # what we ask about each player
KILLS = [getattr(vzd.GameVariable, f"PLAYER{number}_FRAGCOUNT") for number in (1, 2, 3, 4)]
RED, BLUE = (200, 40, 40), (60, 90, 230)


def free_ports(count):
    sockets = [socket.socket(socket.AF_INET, socket.SOCK_DGRAM) for _ in range(count)]
    for one in sockets:
        one.bind(("127.0.0.1", 0))
    ports = [one.getsockname()[1] for one in sockets]
    for one in sockets:
        one.close()
    return ports


@contextmanager
def away_from_the_terminal(log):
    """Programs that start in here write to a log file and cannot touch the terminal. Doom prints hundreds of lines,
    and it turns off showing what you type. When four start at once, that often stays off."""
    terminal = [os.dup(stream) for stream in range(3)]  # what we read, print, and print about errors
    nothing, file = os.open(os.devnull, os.O_RDONLY), os.open(log, os.O_CREAT | os.O_WRONLY | os.O_APPEND)
    try:
        for stream, instead in enumerate((nothing, file, file)):
            os.dup2(instead, stream)
        yield
    finally:
        for stream, before in enumerate(terminal):
            os.dup2(before, stream)
        for one in (*terminal, nothing, file):
            os.close(one)


def team_points(before, after):
    """Points for every player: +1 per 100 damage and +1 per kill by their team, and the rivals lose the same."""
    damage, deaths = (after - before)[:, :2].T
    harm = (damage / 100 + deaths).reshape(-1, 4)  # what happened to each player, one row per match
    red, blue = harm[:, 0] + harm[:, 2], harm[:, 1] + harm[:, 3]
    return np.stack([blue - red, red - blue, blue - red, red - blue], axis=1).reshape(-1).astype(np.float32)


def way_to_nearest_rival(match, player):
    """The most useful word: 4 is straight ahead, 3 to 1 is further and further to the left, and 5 to 7 further and
    further to the right. 0 means that both rivals are dead."""
    x, y, facing = match[player, 3:6]
    rivals = [match[p, 3:5] for p in range(4) if p % 2 != player % 2 and match[p, 2] > 0]
    if not rivals:
        return 0
    nearest_x, nearest_y = min(rivals, key=lambda place: math.dist(place, (x, y)))
    to_the_left = math.degrees(math.atan2(nearest_y - y, nearest_x - x)) - facing
    return 4 - ((round(to_the_left / (360 / 7)) + 3) % 7 - 3)


class TeamDoom(TeamGame):
    """Players 0 and 2 are the red team, 1 and 3 the blue team. The next match has players 4 to 7, and so on."""

    patience = 60  # a match that gives no answer for this many seconds is frozen

    def __init__(self, matches, talk=False, told=False, seconds=60, smooth=False):
        super().__init__(matches, [len(row) + 1 for row in CONTROLS], talk)
        self.told = told
        self.length = int(seconds * 35 / TICS)  # in steps
        self.smooth = smooth  # draw every tic, for films
        self.threads = ThreadPoolExecutor(self.num_envs)
        self.folder = tempfile.TemporaryDirectory()
        self.log = Path(self.folder.name) / "doom.log"
        self.map = build_arena(ARENA, Path(self.folder.name) / "arena.wad")
        for attempt in range(3):
            self.ports = free_ports(matches)
            try:
                with away_from_the_terminal(self.log):
                    self.players = self._everyone(self._join)
                break
            except RuntimeError:  # once in a while another program takes a port just before Doom does
                if attempt == 2:
                    raise
        # Names and teams have to wait until everybody has joined. Before that, Doom can mix them up if the computer
        # is busy. Then a hit counts in one program and not in another, and the four of them drift apart.
        for p, doom in enumerate(self.players):
            doom.send_game_command(f"name Player{p % 4}")
            doom.send_game_command(f"team {1 - p % 2}")  # Doom calls the red team 1 and the blue team 0

    def _settings(self, p):
        match, player = divmod(p, 4)
        doom = vzd.DoomGame()
        doom.set_doom_scenario_path(str(self.map))
        doom.set_doom_map("map01")
        doom.set_doom_config_path(str(Path(self.folder.name) / f"{p}.ini"))  # or all players would share one file
        doom.set_seed(match)  # so that matches start differently
        doom.set_mode(vzd.Mode.PLAYER)  # the game waits for the agent instead of running by itself
        doom.set_window_visible(False)
        doom.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
        doom.set_screen_format(vzd.ScreenFormat.RGB24)
        doom.set_render_hud(False)
        doom.set_labels_buffer_enabled(True)  # says which pixels show a player
        doom.set_available_buttons([getattr(vzd.Button, name) for name in BUTTONS])
        doom.set_available_game_variables([getattr(vzd.GameVariable, name) for name in FACTS])
        doom.add_game_args(f"-host 4 {RULES}" if player == 0 else "-join 127.0.0.1")
        doom.add_game_args(f"-port {self.ports[match]}")
        return doom

    def _join(self, p):
        doom = self._settings(p)
        doom.init()
        return doom

    def _everyone(self, job):
        """Do a job for every player at once. A match only goes on when all four of its players do."""
        self.jobs = []
        try:
            for p in range(self.num_envs):
                self.jobs.append(self.threads.submit(job, p))
            return [one.result(timeout=self.patience) for one in self.jobs]
        except KeyboardInterrupt:
            self._stop_jobs()
            raise
        except (TimeoutError, vzd.ViZDoomUnexpectedExitException, vzd.ViZDoomErrorException) as problem:
            self._stop_jobs()
            last_words = "\n".join(self.log.read_text(errors="replace").splitlines()[-3:])
            advice = "Start again, with --resume if you were training."
            raise RuntimeError(f"A Doom match froze or crashed. {problem}\n{last_words}\n{advice}") from problem

    def _stop_jobs(self):
        """Wait until every job has ended. One that still runs after half a second is probably frozen, and asking that
        Doom to close would freeze us too. So kill it. We find it by its port, which no other program can be using."""
        while wait(self.jobs, timeout=0.5).not_done:
            for port in self.ports:
                subprocess.run(["pkill", "-KILL", "-f", f"vizdoom.*-port {port}( |$)"])

    def reset(self):
        kills = [[doom.get_game_variable(count) for count in KILLS] for doom in self.players]
        if any(kills[p] != kills[p - p % 4] for p in range(self.num_envs)):
            warnings.warn("The four Doom programs of a match disagree about the kills, so its score is not reliable.")
        self._restart()
        # Two players can start on the same spot, which kills one of them. Wait until everybody is there.
        while any(doom.is_player_dead() for doom in self.players):
            self._everyone(lambda p: self.players[p].advance_action(1, True))
        self.steps = 0
        self.words = np.zeros(self.num_envs, int)  # what every player said last
        return self._look()

    def _restart(self):
        for doom in self.players:
            doom.set_action([False] * len(BUTTONS))  # let go of the buttons from the last match
        self._everyone(lambda p: self.players[p].new_episode())

    def step_wait(self):
        before = self.facts
        for p, choices in enumerate(self.actions):
            self._press(p, choices)
        if self.talk:
            self.words = self.actions[:, -1].copy()
        self._play()
        pictures, points = self._look(), team_points(before, self.facts)

        self.steps += 1
        over = self.steps == self.length
        infos = [{} for _ in range(self.num_envs)]
        if over:
            for info, picture in zip(infos, pictures):  # the trainer has to know that only the time was up
                info.update({"terminal_observation": picture, "TimeLimit.truncated": True})
            pictures = self.reset()
        return pictures, points, np.full(self.num_envs, over), infos

    def _press(self, p, choices):
        pressed = [choice == n for choice, row in zip(choices, CONTROLS) for n in range(1, len(row) + 1)]
        self.players[p].set_action(pressed)

    def _play(self):
        """Hold the buttons for 4 tics. Doom freezes if players do several at a time, so go one by one, together."""
        self.frames = []
        for tic in range(TICS):
            look = self.smooth or tic == TICS - 1  # drawing is slow, so only draw when somebody will look
            self._everyone(lambda p: self.players[p].advance_action(1, look))
            if self.smooth:
                self.states = [doom.get_state() for doom in self.players]
                self.frames += self.get_images()[:1]

    def _look(self):
        """What every player sees now."""
        self.states = [doom.get_state() for doom in self.players]
        self.facts = np.array([state.game_variables for state in self.states])
        return np.stack([self._picture(p) for p in range(self.num_envs)])

    def _picture(self, p):
        """What player p sees. Rivals are painted white and the teammate black: in grey, red and blue look the same."""
        first = p - p % 4  # the first of the four players in this match
        me, teammate = p % 4, (p + 2) % 4
        match = self.facts[first : first + 4]
        _, _, health, x, y, _ = match.T
        state = self.states[p]
        view = state.screen_buffer.copy()
        for label in state.labels:
            if label.object_category == "Player":  # not a dead body, and not this player's own gun
                # Doom does not say who it is, and draws others a little behind where they really are. So it is
                # whoever is closest to that spot. Nobody gets further than 33 in one step.
                away = np.maximum(abs(x - label.object_position_x), abs(y - label.object_position_y))
                away[health <= 0] = np.inf
                away[me] = np.inf
                if away.min() < 40:
                    view[state.labels_buffer == label.value] = 0 if away.argmin() == teammate else 255
        picture = shrink(view)
        # Without any words the strip on top stays empty, so that every version sees the same part of the game.
        draw_word(picture, way_to_nearest_rival(match, me) if self.told else self.words[first + teammate])
        return picture

    def get_images(self):
        """Each match for people watching: the red team's two views on the left, the blue team's on the right."""
        matches = []
        for first in range(0, self.num_envs, 4):
            views = [self.states[p].screen_buffer.copy() for p in range(first, first + 4)]
            for player, view in enumerate(views):
                view[:4] = BLUE if player % 2 else RED
                if self.words[first + player]:
                    word = str(self.words[first + player])
                    cv2.putText(view, word, (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            matches.append(np.vstack([np.hstack(views[:2]), np.hstack(views[2:])]))
        return matches

    def close(self):
        self._stop_jobs()  # after Ctrl+C a step can still be going on, and closing Doom then would crash Python
        self.threads.shutdown()
        for doom in self.players:
            doom.close()
        self.folder.cleanup()
