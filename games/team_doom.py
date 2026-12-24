"""2v2 Doom. Red team against blue team in a small arena, with pistols. Everyone respawns until time is up.

Every player is a separate copy of Doom, and the four copies of a match join one local
network game. So while a match runs, it keeps four network ports open on this computer.

Each player only sees what is in front of them. With talk=True they can also say one of
7 words, or stay quiet, every time they move. Only their teammate hears it.
"""
import os
import socket
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path

import cv2
import gymnasium as gym
import numpy as np
import vizdoom as vzd

from .arena import ARENA, build_arena
from .common import PICTURE, WORDS, TeamGame, draw_word, shrink

BUTTONS = ("MOVE_FORWARD", "MOVE_BACKWARD", "MOVE_LEFT", "MOVE_RIGHT", "TURN_LEFT", "TURN_RIGHT", "ATTACK")
FACTS = ("DAMAGE_TAKEN", "DEATHCOUNT", "HEALTH", "POSITION_X", "POSITION_Y")  # what we read about each player
# Teammates cannot hurt each other, bullets never run out, nobody can jump, and dead players come back by
# themselves after about a second, as far from everybody else as possible.
RULES = (
    "-deathmatch +teamplay 1 +teamdamage 0 +sv_infiniteammo 1 +sv_noautoaim 1 +sv_nojump 1 "
    "+sv_forcerespawn 1 +sv_spawnfarthest 1"
)
# The only keys that work for a person, so they can do exactly what the agents can do.
KEYS = {
    "uparrow": "+forward", "downarrow": "+back", "leftarrow": "+left", "rightarrow": "+right", "ctrl": "+attack",
    "w": "+forward", "s": "+back", "a": "+moveleft", "d": "+moveright", "space": "+attack",
}
# They talk with the number keys 1 to 7. A key has to do something in Doom, so these are seven buttons
# that change nothing in this game.
WORD_KEYS = {
    "USE": "+use", "ALTATTACK": "+altattack", "RELOAD": "+reload", "ZOOM": "+zoom",
    "JUMP": "+jump", "MOVE_UP": "+moveup", "MOVE_DOWN": "+movedown",
}
TICS = 4  # each button is held for 4 of Doom's 35 tics per second, like the solo levels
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
def hidden_terminal():
    """While Doom starts, it stops the terminal from showing what you type. With four copies at once it often
    stays that way. So let them start without a terminal, and give it back afterwards."""
    if sys.stdin is None:  # this program has no terminal either
        yield
        return
    terminal, nothing = os.dup(0), os.open(os.devnull, os.O_RDONLY)
    os.dup2(nothing, 0)
    try:
        yield
    finally:
        os.dup2(terminal, 0)
        os.close(terminal), os.close(nothing)


def score(before, after):
    """Points for every player: +1 for each 100 damage and +1 for each kill by their team, and the rivals lose the same."""
    damage, deaths = (after - before)[:, :2].T
    harm = damage / 100 + deaths  # what happened to each player
    red, blue = harm.reshape(-1, 2, 2).sum(axis=1).T  # what happened to each team, match by match
    return np.stack([blue - red, red - blue, blue - red, red - blue], axis=1).reshape(-1).astype(np.float32)


class TeamDoom(TeamGame):
    """Players 0 and 2 are the red team, 1 and 3 the blue team. Button 0 does nothing."""

    def __init__(self, matches=4, talk=False, seed=0, seconds=60, smooth=False, patience=60, person=False):
        self.talk, self.first_seed, self.smooth, self.patience = talk, seed, smooth or person, patience
        self.person = person  # a person takes the first seat, on this computer's screen and keyboard
        self.length = int(seconds * 35 / TICS)
        actions = len(BUTTONS) + 1
        super().__init__(
            matches * 4, PICTURE, gym.spaces.MultiDiscrete([actions, WORDS]) if talk else gym.spaces.Discrete(actions)
        )
        self.threads = ThreadPoolExecutor(self.num_envs)
        self.folder = tempfile.TemporaryDirectory()
        self.map = build_arena(ARENA, Path(self.folder.name) / "arena.wad")
        for tries_left in (2, 1, 0):
            self.ports = free_ports(matches)
            try:
                with hidden_terminal():
                    self.players = self._everyone(self._join)
                break
            except RuntimeError:  # once in a while another program takes a port just before Doom does
                if not tries_left:
                    raise

    def _join(self, p):
        match, player = divmod(p, 4)
        doom = vzd.DoomGame()
        doom.set_doom_scenario_path(str(self.map))
        doom.set_doom_map("map01")
        # Doom remembers settings that a person changes, so keep every copy's settings apart.
        doom.set_doom_config_path(str(Path(self.folder.name) / f"{p}.ini"))
        doom.set_seed(self.first_seed + match)  # so that matches start differently
        doom.set_mode(vzd.Mode.PLAYER)  # the game waits for the agent instead of running by itself
        doom.set_window_visible(False)
        doom.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
        doom.set_screen_format(vzd.ScreenFormat.RGB24)
        doom.set_render_hud(False)
        doom.set_labels_buffer_enabled(True)  # says which pixels belong to which player
        doom.set_available_buttons([getattr(vzd.Button, name) for name in BUTTONS])
        doom.set_available_game_variables([getattr(vzd.GameVariable, name) for name in FACTS])
        doom.add_game_args(f"-host 4 {RULES}" if player == 0 else "-join 127.0.0.1")
        # Doom calls the red team 1 and the blue team 0.
        doom.add_game_args(f"-port {self.ports[match]} +name Player{player} +team {1 - player % 2}")
        by_person = self.person and p == 0
        if by_person:
            doom.set_mode(vzd.Mode.SPECTATOR)  # Doom listens to the keyboard instead of to the agent
            doom.set_window_visible(True)
            doom.set_screen_resolution(vzd.ScreenResolution.RES_800X600)
            doom.set_render_hud(True)
            doom.set_render_messages(True)
            doom.set_available_buttons([getattr(vzd.Button, name) for name in (*BUTTONS, *WORD_KEYS)])
            doom.add_game_args("+use_mouse 0")  # or the mouse cannot leave the window
        doom.init()
        if by_person:
            doom.send_game_command("unbindall")
            numbered = {str(number): action for number, action in enumerate(WORD_KEYS.values(), 1)}
            for key, action in {**KEYS, **numbered}.items():
                doom.send_game_command(f'bind {key} "{action}"')
            doom.send_game_command("con_scaletext 2")  # messages are tiny otherwise
        return doom

    def _everyone(self, job):
        """Do a job for every player at once. A match only moves on when all four of its players do."""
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
            raise RuntimeError(
                f"A Doom match froze or crashed. {problem}\nStart again, with --resume if you were training."
            ) from problem

    def _stop_jobs(self):
        """Give every player a moment to finish. Asking a frozen Doom to close would freeze us too, so then stop its
        processes instead (the ports are ours alone), until every thread has noticed that its Doom is gone."""
        while wait(self.jobs, timeout=0.5).not_done:
            for port in self.ports:
                subprocess.run(["pkill", "-KILL", "-f", f"vizdoom.*-port {port} "])

    def _look(self):
        """What every player sees now."""
        self.states = [doom.get_state() for doom in self.players]
        self.facts = np.array([state.game_variables for state in self.states])
        return np.stack([self._picture(p) for p in range(self.num_envs)])

    def _picture(self, p):
        state = self.states[p]
        view = state.screen_buffer.copy()
        match = self.facts[p - p % 4 :][:4]
        # In grey, red and blue armour look the same. So paint rivals white and the teammate black. Others see a
        # moving player a little behind where they really are, so it is whoever stands closest to that spot.
        for label in state.labels:
            if label.object_category == "Player":  # not a dead body, and not this player's own gun
                away = np.abs(match[:, 3:] - (label.object_position_x, label.object_position_y)).max(axis=1)
                away[p % 4], away[match[:, 2] <= 0] = np.inf, np.inf  # it is not themselves, and nobody dead
                if away.min() < 40:
                    view[state.labels_buffer == label.value] = 0 if away.argmin() % 2 == p % 2 else 255
        picture = shrink(view)
        # The teammate of p is p ^ 2: 0 and 2, 1 and 3. Without talking the word strip just stays empty, so
        # that both versions see the same part of the game and only differ in the words.
        draw_word(picture, self.words[p ^ 2])
        return picture

    def reset(self):
        if not self.person:  # Doom often freezes when it restarts with a person playing, so then we just play on
            for doom in self.players:
                doom.set_action([False] * len(BUTTONS))  # let go of the buttons from the last match
            self._everyone(lambda p: self.players[p].new_episode())
        # Two players can start on the same spot, which kills one of them. Wait until everybody is there.
        while any(doom.is_player_dead() for doom in self.players):
            self._everyone(lambda p: self.players[p].advance_action(1, True))
        self.moves, self.words, self.next_tic, self.heard = 0, np.zeros(self.num_envs, int), 0, []
        return self._look()

    def step_wait(self):
        choices = self.actions.reshape(self.num_envs, -1)
        before = self.facts
        for p, button in enumerate(choices[:, 0]):
            if p or not self.person:  # leave the person's player alone, or it lets go of the keys they hold
                self.players[p].set_action([n + 1 == button for n in range(len(BUTTONS))])
        if self.talk:
            self.words = choices[:, 1].copy()
            if self.person:
                self.words[0] = 0  # until they press a number key
        self.frames = []
        # Doom freezes if players move several tics at a time, so go one tic at a time together.
        for tic in range(TICS):
            if self.person:  # nobody can play at computer speed, so wait for the next of Doom's 35 tics per second
                time.sleep(max(0, self.next_tic - time.time()))
                self.next_tic = max(time.time(), self.next_tic) + 1 / 35
            look = self.smooth or tic == TICS - 1  # drawing is slow, so only draw when somebody will look
            self._everyone(lambda p: self.players[p].advance_action(1, look))
            if self.person and self.talk:
                pressed = np.flatnonzero(self.players[0].get_last_action()[len(BUTTONS) :])
                self.words[0] = pressed[0] + 1 if len(pressed) else self.words[0]
            if self.smooth:
                self.states = [doom.get_state() for doom in self.players]
                self.frames += [] if self.person else self.get_images()[:1]
        pictures = self._look()
        if self.person and self.talk:
            self._tell_person()

        points = score(before, self.facts)
        self.moves += 1
        over, infos = self.moves == self.length, [{} for _ in range(self.num_envs)]
        if over:
            for info, picture in zip(infos, pictures):
                info.update({"terminal_observation": picture, "TimeLimit.truncated": True})
            pictures = self.reset()
        return pictures, points, np.full(self.num_envs, over), infos

    def _tell_person(self):
        """Once a second, show the person the word their teammate said most. Every single one would be a blur."""
        self.heard.append(self.words[2])
        if len(self.heard) == 9:
            word = max(set(self.heard), key=self.heard.count)
            if word:
                self.players[0].send_game_command(f'echo "Your teammate says {word}"')
            self.heard = []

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
        self._stop_jobs()  # after Ctrl+C a move can still be going on, and closing Doom then would crash Python
        self.threads.shutdown()
        for doom in self.players:
            doom.close()
        self.folder.cleanup()
