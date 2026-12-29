"""2v2 Doom: the red team against the blue team in a small arena, with pistols.

Every player is a Doom program of its own, and the four programs of a match join one local network game. So a
running match keeps four network ports open on this computer.

Each player only sees what is in front of them, plus a marker that shows which way their teammate is. What they hear
depends on the version:

    nothing   doom-2v2
    words     doom-2v2-talk: with every step, their teammate says one of 7 words or stays quiet. A second marker shows
              which way the teammate is looking
    pings     doom-2v2-ping: with every step, their teammate can ping the rival they see. Then a white block at the
              edge of the view shows on which side that rival is
"""
import math
import os
import socket
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import vizdoom as vzd

from .arena import ARENA, WHITE, YELLOW, build_arena, seen_from_above
from .common import WORDS, TeamGame, draw_word, shrink
from .doom import BUTTONS, CHOICES, TICS, pressed

HEARS = {"nothing": [], "words": [WORDS], "pings": [2]}  # and how many options that adds to a step
PING_LASTS = 26  # steps, which is 3 seconds
RULES = (
    "-deathmatch +teamplay 1 "  # two teams
    "+teamdamage 0 "  # teammates cannot hurt each other
    "+sv_infiniteammo 1 "  # bullets never run out
    "+sv_noautoaim 1 "  # Doom does not help with aiming
    "+sv_nojump 1 "  # nobody can jump
    "+sv_forcerespawn 1 "  # dead players come back by themselves, after about a second
    "+sv_spawnfarthest 1"  # as far from everybody else as possible
)
# What we ask about each player. DAMAGECOUNT is the damage they did to others.
FACTS = ("DAMAGE_TAKEN", "DEATHCOUNT", "HEALTH", "POSITION_X", "POSITION_Y", "ANGLE", "DAMAGECOUNT")
KILLS = [getattr(vzd.GameVariable, f"PLAYER{number}_FRAGCOUNT") for number in (1, 2, 3, 4)]
RED, BLUE = (200, 40, 40), (60, 90, 230)  # colours in films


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


def own_points(before, after):
    """What each player learns from: +1 per 100 damage they do themselves. The points of the team would teach much more
    slowly, because most of them come from what the other three do. And if damage they take cost points, some teams
    would learn to hide."""
    return ((after - before)[:, 6] / 100).astype(np.float32)


def turn_to_angle(player, angle):
    """How far a player has to turn to look this way: 90 is a quarter to the left, -90 a quarter to the right."""
    return (angle - player[5] + 180) % 360 - 180


def turn_to(player, place):
    """The same, to look at a place."""
    return turn_to_angle(player, math.degrees(math.atan2(place[1] - player[4], place[0] - player[3])))


def teammate_of(p):
    return p - p % 4 + (p + 2) % 4


class TeamDoom(TeamGame):
    """Players 0 and 2 are the red team, 1 and 3 the blue team. The next match has players 4 to 7, and so on."""

    patience = 60  # a match that gives no answer for this many seconds is frozen
    hide_pings = False  # the lessons change this while a team trains

    def __init__(self, matches, hears="nothing", seconds=60, smooth=False):
        super().__init__(matches, CHOICES + HEARS[hears])
        self.hears = hears
        self.length = int(seconds * 35 / TICS)  # in steps
        self.smooth = smooth  # draw every tic, for films
        self.first_seed = np.random.randint(2**30)  # so that players appear at other places every time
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
        doom.set_seed(self.first_seed + match)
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
            advice = "Type the same command again. A training carries on from its last save."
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
            print("Warning: the four Doom programs of a match disagree about the kills. Its score is not reliable.",
                  file=sys.stderr)
        self._restart()
        self.steps = 0
        self.words = np.zeros(self.num_envs, int)  # what every player said last, where 1 can also be a ping
        self.pings = [None] * self.num_envs  # the last ping every player got: which rival, where, and until which step
        pictures = self._look()
        self.at_the_start = self.facts
        return pictures

    def _restart(self):
        for doom in self.players:
            doom.set_action([False] * len(BUTTONS))  # let go of the buttons from the last match
        self._everyone(lambda p: self.players[p].new_episode())
        # Two players can start on the same spot, which kills one of them. Wait until everybody is there.
        while any(doom.is_player_dead() for doom in self.players):
            self._everyone(lambda p: self.players[p].advance_action(1, True))

    def step_wait(self):
        before = self.facts
        for p, choices in enumerate(self.actions):
            self._press(p, choices)
        if HEARS[self.hears]:
            self.words = self.actions[:, -1].copy()
        self._play()
        pictures, points = self._look(), team_points(before, self.facts)
        self.own_points = own_points(before, self.facts)

        self.steps += 1
        over = self.steps == self.length
        infos = [{} for _ in range(self.num_envs)]
        if over:
            for info, picture in zip(infos, pictures):  # the trainer has to know that only the time was up
                info.update({"terminal_observation": picture, "TimeLimit.truncated": True})
            pictures = self.reset()
        return pictures, points, np.full(self.num_envs, over), infos

    def _press(self, p, choices):
        self.players[p].set_action(pressed(choices))

    def _play(self):
        """Hold the buttons for 4 tics. Doom freezes if players do several at a time, so go one by one, together."""
        self.frames = []
        for tic in range(TICS):
            look = self.smooth or tic == TICS - 1  # drawing is slow, so only draw when somebody will look
            self._everyone(lambda p: self.players[p].advance_action(1, look))
            if self.smooth:
                self._read()
                self.frames += self.get_images()[:1]

    def _read(self):
        self.states = [doom.get_state() for doom in self.players]
        self.facts = np.array([state.game_variables for state in self.states])

    def _look(self):
        """What every player sees now."""
        self._read()
        self._ping()
        return np.stack([self._picture(p) for p in range(self.num_envs)])

    def _in_view(self, p):
        """Every living player that p sees: who it is, and what Doom knows about their place on the screen."""
        first = p - p % 4  # the first of the four players in this match
        health, x, y = self.facts[first : first + 4, 2:5].T
        seen = []
        for label in self.states[p].labels:
            if label.object_category == "Player":  # not a dead body, and not this player's own gun
                # Doom does not say who it is, and draws others a little behind where they really are. So it is
                # whoever is closest to that spot. Nobody gets further than 33 in one step.
                away = np.maximum(abs(x - label.object_position_x), abs(y - label.object_position_y))
                away[health <= 0] = np.inf
                away[p % 4] = np.inf
                if away.min() < 40:
                    seen.append((first + away.argmin(), label))
        return seen

    def _rivals_in_view(self, p):
        return [(other, label) for other, label in self._in_view(p) if other % 2 != p % 2]

    def sights(self):
        """Where every player sees a rival, as a number from SIGHTS. If they see two, the larger one counts."""
        sights = np.zeros(self.num_envs, int)
        for p, state in enumerate(self.states):
            if rivals := [label for _, label in self._rivals_in_view(p)]:
                nearest = max(rivals, key=lambda label: label.width)
                across = (nearest.x + nearest.width / 2) / state.screen_buffer.shape[1]  # from 0 to 1
                sights[p] = 1 if across < 3 / 8 else 2 if across <= 5 / 8 else 3
        return sights

    def _pinged(self, p):
        """The rival player p points at: the one closest to where they aim. None if they do not ping or see nobody."""
        if self.hears != "pings" or not self.words[p]:
            return None
        middle = self.states[p].screen_buffer.shape[1] / 2  # a person has a larger screen than agents
        rivals = [(abs(label.x + label.width / 2 - middle), other) for other, label in self._rivals_in_view(p)]
        return min(rivals)[1] if rivals else None

    def _ping(self):
        """A ping marks the place where that rival is now. It stays for 3 seconds, or until they die."""
        for p in range(self.num_envs):
            rival = self._pinged(teammate_of(p))
            if rival is not None:
                self.pings[p] = rival, self.facts[rival, 3:5].copy(), self.steps + PING_LASTS
            elif self.pings[p]:
                rival, _, end = self.pings[p]
                if self.steps >= end or self.facts[rival, 2] <= 0:
                    self.pings[p] = None

    def _ping_side(self, p):
        """On which side player p sees the ping they got: "left", "right" or None. There is none while they see a rival
        themselves, or already look that way."""
        if self.hide_pings or not self.pings[p] or self._rivals_in_view(p):
            return None
        turn = turn_to(self.facts[p], self.pings[p][1])
        return "left" if turn > 25 else "right" if turn < -25 else None

    def _picture(self, p):
        """What player p sees. Rivals are painted white and the teammate black: red and blue look alike in grey."""
        view = self.states[p].screen_buffer.copy()
        for other, label in self._in_view(p):
            view[self.states[p].labels_buffer == label.value] = 0 if other % 2 == p % 2 else 255
        picture = shrink(view)
        # Without words this strip stays empty, so all versions see the same part of the screen.
        draw_word(picture, self.words[teammate_of(p)] if self.hears == "words" else 0)
        # Below it are the markers for the teammate. The middle is straight ahead.
        picture[8:12] = 0
        for turn, brightness in self._markers(p):
            middle = 42 - round(turn / 180 * 38)
            picture[8:12, middle - 2 : middle + 2] = brightness
        if side := self._ping_side(p):
            edge = 8 if side == "left" else 70
            picture[40:49, edge : edge + 6] = 255  # as white as a rival, because players turn to those anyway
        return picture

    def _markers(self, p):
        """What player p gets to know about their teammate while they live: which way they are, in white. A word is no
        use without knowing where the speaker looks. So with words, a grey marker shows which way that is, too."""
        me, teammate = self.facts[p], self.facts[teammate_of(p)]
        if teammate[2] <= 0:
            return []
        looking = [(turn_to_angle(me, teammate[5]), 128)] if self.hears == "words" else []
        return [*looking, (turn_to(me, teammate[3:5]), 255)]

    def points_so_far(self, first):
        """What the red and the blue team have earned in the match that starts with this player."""
        damage, deaths = (self.facts - self.at_the_start)[first : first + 4, :2].T
        harm = damage / 100 + deaths
        return round(harm[1] + harm[3], 2), round(harm[0] + harm[2], 2)

    def _map(self, first):
        """The match from above, with both teams' points and the time left."""
        players = [p for p in range(first, first + 4) if self.facts[p, 2] > 0]
        dots = [(self.facts[p, 3:6], BLUE if p % 2 else RED,
                 str(self.words[p]) if self.hears == "words" and self.words[p] else "") for p in players]
        pings = [(self.facts[p, 3:5], self.facts[rival, 3:5]) for p in players
                 if (rival := self._pinged(p)) is not None]
        picture = seen_from_above(ARENA, 320, dots, pings)
        red, blue = self.points_so_far(first)
        seconds = (self.length - self.steps) * TICS // 35
        for text, x in ((f"red {red:.2f}   blue {blue:.2f}", 8), (f"{seconds // 60}:{seconds % 60:02}", 276)):
            cv2.putText(picture, text, (x, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
        return picture

    def get_images(self):
        """Each match for people watching: a map from above, then the red team's two views on the left and the blue
        team's on the right. In each view, a white marker shows which way the teammate is, and a grey one which way
        they look if they can talk. A yellow block is a ping. The agents see it in white."""
        matches = []
        for first in range(0, self.num_envs, 4):
            views = [self.states[p].screen_buffer.copy() for p in range(first, first + 4)]
            for player, view in enumerate(views):
                view[:4] = BLUE if player % 2 else RED
                me = first + player
                for turn, brightness in self._markers(me):
                    middle, row = 80 - round(turn / 180 * 74), 5 if brightness == 255 else 9
                    view[row : row + 3, middle - 5 : middle + 5] = brightness
                if side := self._ping_side(me):
                    edge = 15 if side == "left" else 133
                    view[57:70, edge : edge + 12] = YELLOW
                if self._pinged(me) is not None or self.hears == "words" and self.words[me]:
                    says = "ping" if self.hears == "pings" else str(self.words[me])
                    cv2.putText(view, says, (5, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2)
            matches.append(np.vstack([self._map(first), np.hstack(views[:2]), np.hstack(views[2:])]))
        return matches

    def close(self):
        self._stop_jobs()  # after Ctrl+C a step can still be going on, and closing Doom then would crash Python
        self.threads.shutdown()
        for doom in self.players:
            doom.close()
        self.folder.cleanup()
