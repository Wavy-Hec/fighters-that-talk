"""play.py: a person plays 2v2 Doom with trained agents. The screen and the keyboard only exist in memory."""
import ctypes
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import vizdoom as vzd
from stable_baselines3 import PPO

import play
from games.common import WORDS, TeamGame, read_word
from games.team_doom import CONTROLS
from play import GAMES, WithPerson

ROOT = Path(__file__).parent.parent
pytestmark = pytest.mark.skipif(not shutil.which("Xvfb"), reason="needs Xvfb, a screen that only exists in memory")
STAND_STILL, WALK = np.zeros((4, 4), int), np.array([(1, 0, 0, 0)] * 4)
QUIET = np.zeros((4, 5), int)  # the same in the talking game, where a word comes last
X, Y, Z, ANGLE = (getattr(vzd.GameVariable, name) for name in ("POSITION_X", "POSITION_Y", "POSITION_Z", "ANGLE"))


@pytest.fixture(autouse=True)
def screen(monkeypatch):
    command = ["Xvfb", ":77", "-screen", "0", "800x600x24", "-nolisten", "tcp"]
    server = subprocess.Popen(command, stderr=subprocess.DEVNULL)
    time.sleep(1)
    monkeypatch.setenv("DISPLAY", ":77")
    yield
    server.terminate()
    server.wait()


@pytest.fixture
def match(screen):
    games = []

    def start(**options):
        games.append(WithPerson(**options))
        games[-1].reset()
        return games[-1]

    yield start
    for game in games:
        game.close()


def place(doom):
    return [doom.get_game_variable(v) for v in (X, Y)]


def test_real_time(match):
    game = match()
    before, started = [place(doom) for doom in game.players], time.time()
    for _ in range(20):
        game.step(WALK)
    moved = [math.dist(a, place(doom)) > 5 for a, doom in zip(before, game.players)]
    assert not moved[0], "the agent moved the person's player"
    assert any(moved[1:])
    assert time.time() - started > 2, "20 steps take 2.3 seconds in real time, so this ran too fast to play"


def test_match_length(match):
    game = match(seconds=1)
    ends = [n for n in range(30) if game.step(STAND_STILL)[2].any()]
    assert ends == [7, 15, 23]  # one second is 8 steps


class Keyboard:
    """Presses keys on the pretend screen, the way a person would."""

    def __init__(self):
        self.x11, self.test = ctypes.CDLL("libX11.so.6"), ctypes.CDLL("libXtst.so.6")
        self.x11.XOpenDisplay.restype = ctypes.c_void_p
        self.x11.XDefaultRootWindow.restype = self.x11.XStringToKeysym.restype = ctypes.c_ulong
        self.screen = ctypes.c_void_p(self.x11.XOpenDisplay(b":77"))
        # Click into the game's window, or it does not get the keys.
        root, parent, count = ctypes.c_ulong(), ctypes.c_ulong(), ctypes.c_uint()
        windows = ctypes.POINTER(ctypes.c_ulong)()
        self.desktop = ctypes.c_ulong(self.x11.XDefaultRootWindow(self.screen))
        self.x11.XQueryTree(self.screen, self.desktop, *map(ctypes.byref, (root, parent, windows, count)))
        self.x11.XSetInputFocus(self.screen, ctypes.c_ulong(windows[count.value - 1]), 2, 0)

    def hold(self, key, down):
        code = self.x11.XKeysymToKeycode(self.screen, ctypes.c_ulong(self.x11.XStringToKeysym(key.encode())))
        self.test.XTestFakeKeyEvent(self.screen, code, down, 0)
        self.x11.XSync(self.screen, 0)

    def mouse_is_free(self):
        """Another program can only take hold of the mouse if the game has not locked it inside its window."""
        nothing_special = 0, 0, 1, 1, 0, 0, 0
        free = self.x11.XGrabPointer(self.screen, self.desktop, *nothing_special) == 0
        self.x11.XUngrabPointer(self.screen, 0)
        return free


def test_keyboard(match):
    game = match(hears="words")
    player, keyboard = game.players[0], Keyboard()

    keyboard.hold("w", True)
    before = place(player)
    for _ in range(6):
        game.step(QUIET)
    keyboard.hold("w", False)
    walked = math.dist(before, place(player))
    assert walked > 60, f"holding W for 0.7 seconds only moved the player {walked:.0f} units"

    for key in "1234567":
        keyboard.hold(key, True)
        for _ in range(3):
            pictures, *_ = game.step(QUIET)
        keyboard.hold(key, False)
        assert game.words.tolist() == [int(key), 0, 0, 0]
        assert read_word(pictures[2]) == int(key), "the teammate did not hear it"
        game.step(QUIET)
        game.step(QUIET)
    assert not game.words.any(), "letting go of the key should mean staying quiet"


class Changed:
    """A Doom program that does some things differently."""

    def __init__(self, doom, **changes):
        self.doom = doom
        self.__dict__.update(changes)

    def __getattr__(self, name):
        return getattr(self.doom, name)


def test_no_jump_when_a_minute_is_over(match):
    game, tics = match(), []
    dead = iter([True] * 5 + [False] * 100)
    game.players[0] = Changed(game.players[0], advance_action=lambda *_: tics.append(1))
    game.players[1] = Changed(game.players[1], is_player_dead=lambda: next(dead))
    game.reset()
    assert not tics, "a person would see the game jump ahead until player 1 is back"


def test_what_a_person_reads(match):
    game, read = match(hears="words"), []
    game.players[0] = Changed(game.players[0], send_game_command=read.append)
    game.facts[[0, 2], 2] = 100
    game.facts[0, 3:6] = 0, 0, 90  # looking north
    around = {"ahead": (0, 500), "on your left": (-500, 0), "on your right": (500, 0), "behind you": (0, -500)}
    for where, place in around.items():
        game.facts[2, 3:5] = place
        game.words[2] = 3
        game.heard = [3] * 5 + [6] * 3
        game._tell()
        assert read[-1] == f'echo "Teammate {where}, says 3"'
    game.words[2], game.heard = 0, [3, 0, 3, 0, 6, 0, 0, 0]
    game._tell()
    assert read[-1] == 'echo "Teammate behind you, says 3"', "quiet is not a word"
    game.heard = [0] * 8
    game._tell()
    assert read[-1] == 'echo "Teammate behind you"'
    game.hears, game.heard = "pings", [0, 0, 6, 2, 0, 0, 0, 0]
    game._tell()
    assert read[-1] == 'echo "Teammate behind you, sees a rival on your left"', "that was the last ping"
    game.facts[2, 2], game.heard = 0, [0, 0, 6, 2, 0, 0, 0, 0]
    game._tell()
    assert read[-1] == 'echo "Teammate dead"', "whatever they pinged before"
    assert max(map(len, read)) <= len('echo "') + 51, "a longer line does not fit on the screen"
    assert len(read) == 8 and game.heard == [], "once a second is enough"


def test_ping_key(match):
    game, keyboard = match(hears="pings"), Keyboard()
    game.step(QUIET)
    assert game.words[0] == 0
    keyboard.hold("1", True)
    for _ in range(3):
        game.step(QUIET)
    keyboard.hold("1", False)
    assert game.words[0] == 1


def test_other_keys_do_nothing(match):
    game = match(hears="words")
    player, keyboard, speed = game.players[0], Keyboard(), {}
    # Normally Shift makes you run in Doom, Alt makes you step sideways, and T opens the chat.
    for key in [None, *"1234567", "Shift_L", "Alt_L", "Caps_Lock", "t"]:
        held = [one for one in (key, "Left") if one]
        for one in held:
            keyboard.hold(one, True)
        for _ in range(4):  # Doom starts turning slowly
            game.step(QUIET)
        angle, tic = player.get_game_variable(ANGLE), player.get_episode_time()
        for _ in range(8):
            game.step(QUIET)
        turned = (player.get_game_variable(ANGLE) - angle) % 360
        speed[key] = turned / (player.get_episode_time() - tic)  # in degrees per tic
        assert player.get_game_variable(Z) == 0, f"{key} made them jump"
        for one in held:
            keyboard.hold(one, False)
        game.step(QUIET)
        game.step(QUIET)
        if key and not key.isdigit():
            assert game.words[0] == 0, f"{key} said a word"
    assert speed[None] > 2
    # Running turns twice as fast.
    assert all(one == pytest.approx(speed[None], rel=0.35) for one in speed.values()), speed


def test_mouse_can_leave_the_window(match):
    game, keyboard = match(), Keyboard()
    for _ in range(5):
        game.step(STAND_STILL)
    assert keyboard.mouse_is_free()


def test_no_screen(monkeypatch):
    monkeypatch.delenv("DISPLAY")
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    with pytest.raises(RuntimeError, match="video"):  # the reason comes from Doom itself
        WithPerson()


@pytest.mark.parametrize("game", GAMES)
def test_included_team_fits_the_game(game):
    agent = PPO.load(ROOT / "agents" / game / "agent.zip")
    says = {"doom-2v2": [], "doom-2v2-talk": [WORDS], "doom-2v2-ping": [2]}[game]
    assert agent.action_space.nvec.tolist() == [len(row) + 1 for row in CONTROLS] + says
    assert agent.observation_space.shape == (4, 84, 84)


@pytest.fixture
def playing(tmp_path, screen):
    """Somebody who has just started a match with the included team, because there is no other one."""
    program = subprocess.Popen(
        [sys.executable, "-u", "play.py", "doom-2v2-talk", "--runs", tmp_path],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
    )
    try:
        deadline = time.time() + 40
        while copies_of_doom(program) < 4 and time.time() < deadline:
            time.sleep(0.2)
        time.sleep(8)  # until everybody has joined the match
        assert program.poll() is None, program.stderr.read()[-1500:]
        yield program
        time.sleep(1)
        assert copies_of_doom(program) == 0, "Doom is still running"
    finally:
        subprocess.run(["pkill", "-KILL", "-s", str(program.pid)])


@pytest.mark.parametrize("cause, goodbye", [
    (vzd.ViZDoomUnexpectedExitException(), "Thanks for playing!"), (TimeoutError(), "Doom froze."),
])
def test_result_and_goodbye(cause, goodbye, tmp_path, monkeypatch, capsys):
    read = []

    class OneDraw(TeamGame):
        """A match that is a draw after one step, and then Doom is gone."""

        players = [SimpleNamespace(send_game_command=read.append)]
        steps = 0

        def __init__(self, hears):
            super().__init__(matches=1, choices=[3])

        def reset(self):
            return np.zeros((4, 84, 84, 1), np.uint8)

        def step_wait(self):
            self.steps += 1
            if self.steps == 2:
                raise RuntimeError("A Doom match froze or crashed.") from cause
            almost_nothing = np.full(4, -1e-9, np.float32)  # what adding and subtracting the same damage can leave
            infos = [{"terminal_observation": np.zeros((84, 84, 1), np.uint8)} for _ in range(4)]
            return self.reset(), almost_nothing, np.ones(4, bool), infos

        def close(self):
            pass

    (tmp_path / "doom-2v2").mkdir()
    (tmp_path / "doom-2v2" / "agent.zip").touch()
    agent = SimpleNamespace(predict=lambda pictures: (np.zeros((4, 1), int), None))
    monkeypatch.setattr(play, "WithPerson", OneDraw)
    monkeypatch.setattr(play.PPO, "load", lambda file: agent)
    monkeypatch.setattr(play.signal, "signal", lambda *_: None)
    monkeypatch.setattr(sys, "argv", ["play.py", "doom-2v2", "--runs", str(tmp_path)])
    play.main()
    printed = capsys.readouterr().out
    assert "You play with your own team.\n" in printed, "somebody who has a team does not need to train one"
    assert "It is a draw: +0.0 points\n" in printed and read == ['echo "It is a draw: +0.0 points"']
    assert goodbye in printed.splitlines()[-1]


def copies_of_doom(program):
    found = subprocess.run(["pgrep", "-s", str(program.pid), "-f", "vizdoom/vizdoom "], capture_output=True).stdout
    return len(found.split())


@pytest.mark.parametrize("how", ["-TERM", "-KILL"], ids=["closed", "crashed"])
def test_window_closed(how, playing):
    # Closing the window ends the person's copy of Doom. It is the host, the one with "-host" in its command.
    subprocess.run(["pkill", how, "-s", str(playing.pid), "-f", "vizdoom/vizdoom .*-host"], check=True)
    said, _ = playing.communicate(timeout=20)
    assert playing.returncode == 0 and "Thanks for playing" in said
    assert "the team that comes with the project" in said


def test_stopped_while_starting(tmp_path):
    program = subprocess.Popen(
        [sys.executable, "-u", "play.py", "doom-2v2", "--runs", tmp_path],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
    )
    try:
        deadline = time.time() + 40
        while not copies_of_doom(program) and time.time() < deadline:
            time.sleep(0.1)
        os.killpg(program.pid, signal.SIGINT)  # Ctrl+C reaches the script and everything it started
        said, problems = program.communicate(timeout=20)
        assert said.endswith("Stopped.\n") and "Traceback" not in problems
        assert copies_of_doom(program) == 0, "Doom is still running"
    finally:
        subprocess.run(["pkill", "-KILL", "-s", str(program.pid)])


def test_program_stopped(playing):
    playing.terminate()
    playing.wait(timeout=20)
