"""play.py and watch.py, with a screen and a keyboard that only exist in memory."""
import ctypes
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pygame
import pytest
import vizdoom as vzd
from stable_baselines3 import PPO

import play
from games.arena import WHITE, YELLOW
from games.common import TeamGame
from games.duel import DUELS
from play import DOOM_GAMES, CrewDoomAsGunner, CrewDoomWithPerson, TeamDoomWithPerson, Window

ROOT = Path(__file__).parent.parent
pytestmark = pytest.mark.skipif(not shutil.which("Xvfb"), reason="needs Xvfb: sudo apt install xvfb libxtst6")
STAND_STILL, WALK = np.zeros((4, 4), int), np.array([(1, 0, 0, 0)] * 4)
QUIET = np.zeros((4, 5), int)  # the same, for games with pings or words
X, Y, Z, ANGLE = (getattr(vzd.GameVariable, name) for name in ("POSITION_X", "POSITION_Y", "POSITION_Z", "ANGLE"))


@pytest.fixture(autouse=True)
def screen(monkeypatch):
    command = ["Xvfb", "-displayfd", "1", "-screen", "0", "800x600x24", "-nolisten", "tcp"]
    server = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    monkeypatch.setenv("DISPLAY", f":{server.stdout.readline().strip()}")  # once it is ready, it prints its number
    yield
    pygame.quit()
    server.terminate()
    server.wait()


@pytest.fixture
def match(screen):
    games = []

    def start(kind=TeamDoomWithPerson, **options):
        games.append(kind(Window(), **options))
        games[-1].reset()
        return games[-1]

    yield start
    for game in games:
        game.close()


def place(doom):
    return [doom.get_game_variable(v) for v in (X, Y)]


def test_real_time(match):
    game = match()
    before, started = [place(doom) for doom in game.programs], time.time()
    for _ in range(20):
        game.step(WALK)
    moved = [math.dist(a, place(doom)) > 5 for a, doom in zip(before, game.programs)]
    assert not moved[0], "the agent moved the person's player"
    assert any(moved[1:])
    assert time.time() - started > 2, "20 steps take 2.3 seconds in real time"


def test_match_length(match):
    game = match(seconds=1)
    ends = [n for n in range(30) if game.step(STAND_STILL)[2].any()]
    assert ends == [7, 15, 23]  # one second is 8 steps


class Keyboard:
    """Presses keys on the pretend screen."""

    def __init__(self):
        self.x11, self.test = ctypes.CDLL("libX11.so.6"), ctypes.CDLL("libXtst.so.6")
        self.x11.XOpenDisplay.restype = ctypes.c_void_p
        self.x11.XDefaultRootWindow.restype = self.x11.XStringToKeysym.restype = ctypes.c_ulong
        # Without this, any X11 error ends the whole program, for example if the window is not visible yet.
        self.ignore = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)(lambda screen, error: 0)
        self.x11.XSetErrorHandler(self.ignore)
        self.screen = ctypes.c_void_p(self.x11.XOpenDisplay(None))
        self.desktop = ctypes.c_ulong(self.x11.XDefaultRootWindow(self.screen))
        deadline = time.time() + 40
        while not self.focus_window():
            assert time.time() < deadline, "there is no window that takes the keys"
            time.sleep(0.1)

    def focus_window(self):
        """Without the focus, the game gets no keys."""
        root, parent, focused, count = ctypes.c_ulong(), ctypes.c_ulong(), ctypes.c_ulong(), ctypes.c_uint()
        windows = ctypes.POINTER(ctypes.c_ulong)()
        self.x11.XQueryTree(self.screen, self.desktop, *map(ctypes.byref, (root, parent, windows, count)))
        if not count.value:
            return False
        window = windows[count.value - 1]
        self.x11.XSetInputFocus(self.screen, ctypes.c_ulong(window), 2, 0)
        self.x11.XGetInputFocus(self.screen, ctypes.byref(focused), ctypes.byref(ctypes.c_int()))
        return focused.value == window

    def hold(self, key, down):
        code = self.x11.XKeysymToKeycode(self.screen, ctypes.c_ulong(self.x11.XStringToKeysym(key.encode())))
        self.test.XTestFakeKeyEvent(self.screen, code, down, 0)
        self.x11.XSync(self.screen, 0)

    def mouse_is_free(self):
        """Another program can only take hold of the mouse if the game has not locked it inside its window."""
        free = self.x11.XGrabPointer(self.screen, self.desktop, 0, 0, 1, 1, 0, 0, 0) == 0  # 0 is GrabSuccess
        self.x11.XUngrabPointer(self.screen, 0)
        return free


def test_walking(match):
    game, keyboard = match(), Keyboard()
    keyboard.hold("w", True)
    before = place(game.programs[0])
    for _ in range(6):
        game.step(STAND_STILL)
    keyboard.hold("w", False)
    walked = math.dist(before, place(game.programs[0]))
    assert walked > 60, f"holding W for 0.7 seconds only moved the player {walked:.0f} units"


def test_a_person_walks_and_their_gunner_shoots(match):
    game, keyboard = match(CrewDoomWithPerson, talk=True), Keyboard()
    agents = QUIET.copy()
    agents[0], agents[2] = (2, 2, 1, 1, 7), (2, 2, 2, 1, 7)  # what the agent presses for both red players
    for key, walks in (("w", [1, 0, 0, 0]), ("Left", [0, 0, 1, 0]), ("d", [0, 0, 0, 1]), ("space", [0, 0, 0, 0])):
        keyboard.hold(key, True)
        for _ in range(3):
            game.step(agents)
        # Forward, back, step left and step right by the person. Turn left, turn right and shoot by the agent.
        assert game.programs[0].get_last_action() == [*walks, 0, 1, 1], key
        keyboard.hold(key, False)
        game.step(agents)
        game.step(agents)


def test_a_person_shoots_and_their_lookout_walks(match):
    game, keyboard = match(CrewDoomAsGunner, talk=True), Keyboard()
    agents = QUIET.copy()
    agents[0], agents[2] = (1, 2, 1, 1, 7), (2, 1, 1, 1, 5)  # what the agent presses for both red players
    for key, turns in (("Left", [1, 0, 0]), ("d", [0, 1, 0]), ("space", [0, 0, 1]), ("w", [0, 0, 0]), ("3", [0, 0, 0])):
        keyboard.hold(key, True)
        for _ in range(3):
            game.step(agents)
        # Forward, back, step left and step right by the agent. Turn left, turn right and shoot by the person.
        assert game.programs[0].get_last_action() == [1, 0, 0, 1, *turns], key
        assert game.words[0] == 7, "only the lookout can say words"
        keyboard.hold(key, False)
        game.step(agents)
        game.step(agents)


@pytest.mark.parametrize("options, kind", [([], CrewDoomWithPerson), (["--gunner"], CrewDoomAsGunner)])
def test_lookout_or_gunner(options, kind, tmp_path, screen, monkeypatch):
    started = []
    monkeypatch.setattr(play, "play_doom", lambda match, *_: started.append(match))
    monkeypatch.setattr(play.signal, "signal", lambda *_: None)
    monkeypatch.setattr(sys, "argv", ["play.py", "doom-crew-talk", "--runs", str(tmp_path), *options])
    play.main()
    started[0].close()
    assert type(started[0]) is kind and started[0].talk


def test_an_agent_as_the_lookout_sees_what_it_saw_in_training(match, monkeypatch):
    status_bars = []
    monkeypatch.setattr(vzd.DoomGame, "set_render_hud", lambda doom, shown: status_bars.append(shown))
    game = match(CrewDoomAsGunner, talk=True)
    assert status_bars == [False, False]
    assert [state.screen_buffer.shape for state in game.states] == [(120, 160, 3)] * 2


@pytest.mark.parametrize("game", ["doom-2v2", "boxing-1v1"])
def test_no_gunner_in_other_games(game, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["play.py", game, "--gunner"])
    with pytest.raises(SystemExit):
        play.main()
    assert "Only doom-crew-talk has a gunner." in capsys.readouterr().err


def test_the_gunner_sees_the_word_and_the_way_they_face(match, monkeypatch):
    game, texts = match(CrewDoomAsGunner, talk=True), []
    monkeypatch.setattr(Window, "write", lambda self, text, *_, **place: texts.append(text))

    def drawn(word, angle, health=100):
        texts.clear()
        game.words[0], game.facts[0, 5], game.facts[0, 2] = word, angle, health
        game._draw()
        x, y = np.nonzero(pygame.surfarray.array3d(game.window.picture).min(axis=2) > 200)  # only the white part
        return texts[:-3], (x.mean(), y.mean()) if len(x) else None  # the last texts are the points and the clock

    said, east = drawn(word=7, angle=0)
    assert said == ["7"]
    said, north = drawn(word=0, angle=90)
    assert said == []
    assert east[0] > 550 and north[1] < 200 and north[0] == pytest.approx(400, abs=1)
    assert drawn(word=0, angle=0, health=0) == ([], None), "nothing while the person is dead"


def test_saying_words(match):
    game, keyboard = match(CrewDoomWithPerson, talk=True), Keyboard()
    for key in "1234567":
        keyboard.hold(key, True)
        for _ in range(3):
            pictures, *_ = game.step(QUIET)
        keyboard.hold(key, False)
        assert game.words.tolist() == [int(key), 0, 0, 0]
        heard = np.flatnonzero(pictures[2].all(axis=(0, 2)))
        assert heard.tolist() == list(range(12 * int(key) - 12, 12 * int(key))), "the gunner did not hear it"
        game.step(QUIET)
        game.step(QUIET)
    assert not game.words.any(), "letting go of the key should mean staying quiet"


def test_the_last_word_counts(match, monkeypatch):
    game, held = match(CrewDoomWithPerson, talk=True), iter([[7], [7, 4], [7, 4], [4]])  # in the 4 tics of a step
    monkeypatch.setattr(game.window, "keys", lambda: ([], next(held)))
    game.step(QUIET)
    assert game.words[0] == 4


def test_a_new_match_starts_from_the_beginning(match):
    game = match(seconds=1)
    game.facts[1, 0] += 50  # as if you had hit somebody
    while not game.step(STAND_STILL)[2].any():
        pass
    assert game.points_so_far(0) == (0, 0) and game.steps == 0
    assert all(doom.get_game_variable(vzd.GameVariable.HEALTH) == 100 for doom in game.programs)


@pytest.fixture
def reads(match, monkeypatch):
    """A function that returns the texts in the window, and how far from the left each one is."""

    def draw(game):
        texts = {}

        def write(self, text, font, colour, ground=None, **place):
            [(x, _)] = place.values()  # for example midtop=(x, y)
            texts[text.strip()] = x

        monkeypatch.setattr(Window, "write", write)
        game._draw()
        return texts

    return draw


def test_where_the_teammate_is(match, reads):
    game = match()
    game.facts[0, 3:6] = 0, 0, 90  # looking north
    game.facts[[0, 2], 2] = 100
    for place, x in {(0, 500): 400, (-500, 0): 200, (500, 0): 600}.items():  # ahead, on the left, on the right
        game.facts[2, 3:5] = place
        assert reads(game)["teammate"] == pytest.approx(x)
    game.facts[2, 2] = 0
    assert "teammate" not in reads(game), "the teammate is dead"


def test_the_window_shows_what_the_words_mean(match, monkeypatch):
    game, texts = match(CrewDoomWithPerson, talk=True), []
    monkeypatch.setattr(Window, "write", lambda self, text, *_, ground, **place: texts.append((text.strip(), ground)))
    game.best_words = [0, 6, 7, 4]
    game.words[:] = 4, 6, 7, 6  # only yours counts
    game._draw_strip()
    assert texts == [("6 on the left", WHITE), ("7 in the middle", WHITE), ("4 on the right", YELLOW)]


def test_where_the_pinged_rival_is(match, reads):
    game = match(ping=True)
    assert "rival" not in reads(game)
    game.facts[0, 3:6] = 0, 0, 90
    game.pings[0] = 1, (-500, 0), 26  # the teammate pinged player 1 there, until step 26
    assert reads(game)["rival"] == pytest.approx(200), "on the left"
    game.facts[0, 5] = 180  # you turn to the left
    assert reads(game)["rival"] == pytest.approx(400), "now it is straight ahead"
    game.reset()
    assert "rival" not in reads(game), "a ping ends with its match"


def test_the_window_shows_what_your_fighter_sees(match):
    game = match()
    game._draw()
    window = pygame.surfarray.array3d(game.window.picture).swapaxes(0, 1)
    assert (window[150:] == game.states[0].screen_buffer[150:]).all()  # below the strip, the points and the clock


def test_the_result_covers_neither_the_clock_nor_the_circle(match):
    game = match(CrewDoomAsGunner, talk=True)
    game.facts[0, 5] = 90  # the dot is at the top of the circle

    def window():
        game._draw()
        return pygame.surfarray.array3d(game.window.picture).min(axis=2)

    before = window()
    game.window.tell(1, play.Level(2))
    changed = window() != before
    assert changed.any() and not (changed & (before > 0)).any()


def test_score_clock_and_result(match, reads):
    game = match()
    game.at_the_start = game.facts.copy()
    game.facts[1, :2] += 40, 1  # your team shot a rival who was hurt already
    game.facts[2, 0] += 30
    texts = reads(game)
    assert texts["1.40"] < 100 and texts["0.30"] > 700 and "1:00" in texts
    game.window.tell(1.1, play.Level(2))
    assert "You won. Next: level 2" in reads(game)
    time.sleep(2)
    assert "You won. Next: level 2" not in reads(game), "it only shows for two seconds"


def test_ping_key(match):
    game, keyboard = match(ping=True), Keyboard()
    game.step(np.array([(0, 0, 0, 0, 1)] * 4))  # the agent pings with every player
    assert game.words.tolist() == [0, 1, 1, 1], "the agent must not ping for the person"
    keyboard.hold("1", True)
    for _ in range(3):
        game.step(QUIET)
    keyboard.hold("1", False)
    assert game.words[0] == 1


def test_a_short_tap_pings(match, monkeypatch):
    game, held = match(ping=True), iter([[1], [], [], []])  # in each of the 4 tics of a step
    monkeypatch.setattr(game.window, "keys", lambda: ([], next(held)))
    game.step(QUIET)
    assert game.words[0] == 1


def test_only_1_pings(match):
    game, keyboard = match(ping=True), Keyboard()
    keyboard.hold("2", True)
    for _ in range(3):
        game.step(QUIET)
    keyboard.hold("2", False)
    assert game.words[0] == 0


def test_closing_the_window(match):
    game = match()
    pygame.event.post(pygame.event.Event(pygame.QUIT))
    with pytest.raises(KeyboardInterrupt):
        game.step(STAND_STILL)


def test_a_quick_tap_on_escape():
    window = Window()
    for kind in (pygame.KEYDOWN, pygame.KEYUP):  # pressed and let go before the window looks again
        pygame.event.post(pygame.event.Event(kind, key=pygame.K_ESCAPE))
    with pytest.raises(KeyboardInterrupt):
        window.keys()


def test_a_tap_between_two_looks_at_the_keyboard():
    window, keyboard = Window(), Keyboard()
    window.keys()
    for key in ("1", "space"):
        keyboard.hold(key, True)
        keyboard.hold(key, False)
    time.sleep(0.1)
    assert window.keys() == (["ATTACK"], [1])
    assert window.keys() == ([], []), "a tap only counts once"


def test_the_last_key_comes_last():
    window, keyboard = Window(), Keyboard()

    def after(key, down):
        keyboard.hold(key, down)
        time.sleep(0.1)
        return window.keys()

    assert after("Up", True) == (["MOVE_FORWARD"], [])
    assert after("Right", True) == (["MOVE_FORWARD", "TURN_RIGHT"], [])
    assert after("Up", False) == (["TURN_RIGHT"], [])
    assert after("Up", True) == (["TURN_RIGHT", "MOVE_FORWARD"], [])
    assert after("Right", False) == (["MOVE_FORWARD"], [])
    assert after("Up", False) == ([], [])
    assert after("7", True) == ([], [7])
    assert after("4", True) == ([], [7, 4])
    assert after("7", False) == ([], [4])


def test_slow_steps_do_not_slow_down_the_game(monkeypatch):
    now = 1000

    def sleep(seconds):
        nonlocal now
        now += seconds

    window = Window()
    monkeypatch.setattr(play, "time", SimpleNamespace(time=lambda: now, sleep=sleep))
    for picture in range(400):
        if picture % 4 == 0:
            now += 0.06  # while the game gets the next four pictures ready
        window.wait(35)
    assert now - 1000 == pytest.approx(400 / 35, rel=0.02)


def test_other_keys_do_nothing(match):
    game = match(ping=True)
    player, keyboard, speed = game.programs[0], Keyboard(), {}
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
        if key != "1":
            assert game.words[0] == 0, f"{key} pinged"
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
    with pytest.raises(RuntimeError, match="no screen"):
        Window()


@pytest.mark.parametrize("game", [*DOOM_GAMES, *DUELS])
def test_included_agent_has_the_same_buttons(game):
    assert PPO.load(ROOT / "agents" / game / "agent.zip").action_space == play.buttons(game)


def test_an_agent_with_other_buttons(tmp_path, monkeypatch, capsys):
    (tmp_path / "pong-1v1").mkdir()
    shutil.copy(ROOT / "agents" / "boxing-1v1" / "agent.zip", tmp_path / "pong-1v1")
    monkeypatch.setattr(sys, "argv", ["play.py", "pong-1v1", "--runs", str(tmp_path)])
    with pytest.raises(SystemExit):
        play.main()
    assert "trained with other buttons" in capsys.readouterr().err


@contextmanager
def running(*command):
    """Start one of the scripts, and in the end kill everything it has started."""
    program = subprocess.Popen(
        [sys.executable, "-u", *command],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
    )
    try:
        yield program
    finally:
        subprocess.run(["pkill", "-KILL", "-s", str(program.pid)])


@pytest.fixture
def playing(tmp_path, screen):
    """play.py, once a match with the included team has started."""
    with running("play.py", "doom-2v2-ping", "--runs", tmp_path) as program:
        deadline = time.time() + 40
        while copies_of_doom(program) < 4 and time.time() < deadline:
            time.sleep(0.2)
        time.sleep(8)  # until all players have joined the match
        assert program.poll() is None, program.stderr.read()[-1500:]
        yield program
        time.sleep(1)
        assert copies_of_doom(program) == 0, "Doom is still running"


def test_next_level():
    for before, lead, after in ((1, 1.3, 2), (5, 1.3, 5), (5, -2, 4), (1, -2, 1), (3, 0, 3)):
        level = play.Level(before)
        level.next(lead)
        assert level.number == after


@pytest.mark.parametrize("number, every", [(5, 1), (4, 2), (1, 5)])
def test_rivals_react_more_slowly_on_lower_levels(number, every):
    level = play.Level(number)
    pressed = [level.slow(np.array([step])).item() for step in range(21)]
    assert pressed == [step - step % every for step in range(21)]
    level.next(lead=0)
    assert level.slow(np.array([99])).item() == 99, "the next match starts with a new choice"


@pytest.mark.parametrize("number, share", [(5, 0), (4, 0.1), (1, 0.4)])
def test_rivals_in_surround_are_more_careless_on_lower_levels(number, share):
    level, draws = play.Level(number), np.array([[2], [3], [3], [1], [3]])
    pressed = np.bincount([level.careless(draws, buttons=5) for _ in range(20_000)], minlength=5) / 20_000
    assert pressed == pytest.approx([share / 5, share / 5, share / 5, 1 - share * 4 / 5, share / 5], abs=0.02)


class PretendMatch(TeamGame):
    """Remembers what all players press. It ends in a draw after 4 steps, and then the window is closed."""

    def __init__(self, window):
        super().__init__(matches=1, choices=[3])
        self.pressed = []
        PretendMatch.latest = self

    def reset(self):
        return np.zeros((4, 84, 84, 1), np.uint8)

    def step_wait(self):
        if len(self.pressed) == 4:
            raise KeyboardInterrupt
        self.pressed.append(self.actions[:, 0].tolist())
        rounding_error = np.full(4, -1e-9, np.float32)
        infos = [{"terminal_observation": np.zeros((84, 84, 1), np.uint8)} for _ in range(4)]
        return self.reset(), rounding_error, np.full(4, len(self.pressed) == 4), infos


def test_a_draw_on_level_4(tmp_path, monkeypatch, capsys):
    (tmp_path / "doom-2v2").mkdir()
    (tmp_path / "doom-2v2" / "agent.zip").touch()
    choices = (np.full((4, 1), step) for step in range(9))
    agent = SimpleNamespace(
        predict=lambda pictures: (next(choices), None), action_space=play.buttons("doom-2v2"), best_words=[0, 6, 7, 4])
    monkeypatch.setitem(DOOM_GAMES, "doom-2v2", PretendMatch)
    monkeypatch.setattr(play.PPO, "load", lambda file: agent)
    monkeypatch.setattr(play.signal, "signal", lambda *_: None)
    monkeypatch.setattr(sys, "argv", ["play.py", "doom-2v2", "--runs", str(tmp_path), "--level", "4"])
    with pytest.raises(KeyboardInterrupt):
        play.main()
    printed = capsys.readouterr().out
    assert f"This is the agent in {tmp_path / 'doom-2v2'}\n" in printed
    assert printed.endswith("\nIt is a draw. Next: level 4\n")
    played = PretendMatch.latest
    assert played.pressed == [[0, 0, 0, 0], [1, 0, 1, 0], [2, 2, 2, 2], [3, 2, 3, 2]], "only the rivals are slow"
    assert played.best_words == [0, 6, 7, 4]


def copies_of_doom(program):
    found = subprocess.run(["pgrep", "-s", str(program.pid), "-f", "vizdoom/vizdoom "], capture_output=True).stdout
    return len(found.split())


def test_escape(playing):
    Keyboard().hold("Escape", True)
    said, _ = playing.communicate(timeout=20)
    assert playing.returncode == 0 and said.endswith("stopped\n")
    assert "the agent that comes with the project" in said


def test_doom_crashed(playing):
    subprocess.run(["pkill", "-KILL", "-s", str(playing.pid), "-f", "vizdoom/vizdoom .*-host"], check=True)
    _, problem = playing.communicate(timeout=20)
    assert playing.returncode != 0 and "froze or crashed" in problem and "Traceback" not in problem


@pytest.mark.parametrize("game, key", [("boxing-1v1", "Left"), ("surround-1v1", "Down"), ("pong-1v1", "Down")])
def test_duel(game, key, monkeypatch):
    """A person holds a key for a second and then closes the window."""
    keyboard, pictures = None, []

    def show(self):
        nonlocal keyboard
        pictures.append(pygame.surfarray.array3d(self.picture))
        pygame.display.flip()
        if len(pictures) == 30:
            keyboard = Keyboard()
            keyboard.hold(key, True)
        if len(pictures) == 90:
            pygame.event.post(pygame.event.Event(pygame.QUIT))

    window = Window()
    draws = set()

    def predict(pictures):
        draws.add(len(pictures))
        return np.zeros((len(pictures), 1), int), None

    agent = SimpleNamespace(predict=predict)
    monkeypatch.setattr(Window, "show", show)
    started = time.time()
    with pytest.raises(KeyboardInterrupt):
        play.play_duel(game, agent, window, play.Level(5))
    assert 1 < time.time() - started < 6, "90 pictures at 60 per second take 1.5 seconds"
    keyboard.hold(key, False)
    before, after = (pictures[n][:, 370:].astype(int) for n in (28, -1))  # nothing gets that far down by itself
    assert (abs(before - after).sum(axis=2) > 60).mean() > 0.001, "nothing moved"
    assert draws == {5 if game == "surround-1v1" else 1}, "only in Surround, the agent draws five times"


def test_a_match_ends_and_the_next_one_starts(monkeypatch, capsys):
    class ShortMatch:
        matches, screen, rules = 0, np.zeros((210, 160, 3), np.uint8), DUELS["boxing-1v1"]

        def __init__(self, game):
            pass

        def reset(self):
            ShortMatch.matches += 1
            if self.matches == 3:
                raise KeyboardInterrupt
            self.over, self.lead = False, 0

        def step(self):
            return range(4)

        def frame(self, agent, person):
            self.over, self.lead = True, [12, -12][self.matches - 1]  # you lose, and then you win

        def picture(self, player):
            return np.zeros((84, 84, 1), np.uint8)

    monkeypatch.setattr(play, "Duel", ShortMatch)
    agent = SimpleNamespace(predict=lambda pictures: (np.zeros((1, 1), int), None))
    with pytest.raises(KeyboardInterrupt):
        play.play_duel("boxing-1v1", agent, Window(), play.Level(3))
    assert capsys.readouterr().out == "You lost. Next: level 2\nYou won. Next: level 3\n"


@pytest.mark.parametrize("game", ["breakout", "doom-2v2-ping"])
def test_watching(game, tmp_path, monkeypatch):
    monkeypatch.delenv("PYGAME_HIDE_SUPPORT_PROMPT")  # importing play.py has set it, but a person starts without it
    with running("watch.py", game, "--runs", tmp_path) as program:
        keyboard = Keyboard()
        time.sleep(3)
        assert program.poll() is None, program.stderr.read()[-1500:]
        keyboard.hold("Escape", True)
        said, problems = program.communicate(timeout=60)
        assert said.startswith("This is the agent that comes with the project"), problems[-1500:]
        assert said.endswith("stopped\n"), problems[-1500:]
        assert program.returncode == 0 and copies_of_doom(program) == 0


def test_stopped_while_starting(tmp_path):
    with running("play.py", "doom-2v2", "--runs", tmp_path) as program:
        deadline = time.time() + 40
        while not copies_of_doom(program) and time.time() < deadline:
            time.sleep(0.1)
        os.killpg(program.pid, signal.SIGINT)  # Ctrl+C reaches the script and everything it started
        said, problems = program.communicate(timeout=20)
        assert said.endswith("stopped\n") and "Traceback" not in problems
        assert copies_of_doom(program) == 0, "Doom is still running"


def test_program_stopped(playing):
    playing.terminate()
    playing.wait(timeout=20)
