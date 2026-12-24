"""play.py: a person plays 2v2 Doom with trained agents. The screen and the keyboard only exist in memory."""
import ctypes
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import vizdoom as vzd

from games.common import read_word
from play import WithPerson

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
    game = match(talk=True)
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


def test_other_keys_do_nothing(match):
    game = match(talk=True)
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


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    folder = tmp_path_factory.mktemp("runs")
    train = [sys.executable, "train.py", "doom-2v2-talk", "--steps", "256", "--copies", "1", "--runs", folder]
    subprocess.run(train, cwd=ROOT, capture_output=True, check=True)
    return folder


@pytest.fixture
def playing(runs, screen):
    """Somebody who has just started a match."""
    program = subprocess.Popen(
        [sys.executable, "-u", "play.py", "doom-2v2-talk", "--runs", runs],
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


def copies_of_doom(program):
    found = subprocess.run(["pgrep", "-s", str(program.pid), "-f", "vizdoom/vizdoom "], capture_output=True).stdout
    return len(found.split())


@pytest.mark.parametrize("how", ["-TERM", "-KILL"], ids=["closed", "crashed"])
def test_window_closed(how, playing):
    # Closing the window ends the person's copy of Doom. It is the host, the one with "-host" in its command.
    subprocess.run(["pkill", how, "-s", str(playing.pid), "-f", "vizdoom/vizdoom .*-host"], check=True)
    said, _ = playing.communicate(timeout=20)
    assert playing.returncode == 0 and "Thanks for playing" in said


def test_program_stopped(playing):
    playing.terminate()
    playing.wait(timeout=20)
