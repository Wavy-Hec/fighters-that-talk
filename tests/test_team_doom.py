"""2v2 Doom: red team (players 0 and 2) against blue team (players 1 and 3), each seeing only their own view."""
import _thread
import ctypes
import math
import os
import pty
import random
import shutil
import socket
import subprocess
import sys
import termios
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import vizdoom as vzd

from games import team_doom
from games.common import read_word
from games.team_doom import TeamDoom, score

ROOT = Path(__file__).parent.parent
NOTHING, FORWARD, TURN_LEFT, TURN_RIGHT, SHOOT = 0, 1, 5, 6, 7
X, Y = vzd.GameVariable.POSITION_X, vzd.GameVariable.POSITION_Y


@pytest.fixture
def match():
    games = []

    def start(**options):
        games.append(TeamDoom(matches=1, **options))
        games[-1].reset()
        return games[-1]

    yield start
    for game in games:
        game.close()


def seen_by(game, viewer, other):
    """Where player `other` is on the viewer's screen, or None if they are hidden or dead."""
    if game.players[other].is_player_dead():
        return None
    spot = [game.players[other].get_game_variable(v) for v in (X, Y)]
    for label in game.players[viewer].get_state().labels:
        # Others see a moving player a few units behind where they really are.
        if label.object_name == "DoomPlayer" and math.dist(spot, (label.object_position_x, label.object_position_y)) < 16:
            return label


def hunt(game, hunter, targets):
    """A simple bot: wander until it sees a target, then turn toward the target and shoot."""
    here = [game.players[hunter].get_game_variable(v) for v in (X, Y)]
    fresh = {"was": (0, 0), "walked": False, "turning": 0, "dice": random.Random(hunter)}
    memory = game.__dict__.setdefault("bots", {}).setdefault(hunter, fresh)
    stuck = memory["walked"] and math.dist(here, memory["was"]) < 5
    memory["was"], memory["walked"] = here, False
    in_view = [label for label in (seen_by(game, hunter, t) for t in targets) if label]
    if in_view:
        middle = max(in_view, key=lambda label: label.width).x + max(in_view, key=lambda label: label.width).width / 2
        return TURN_LEFT if middle < 70 else TURN_RIGHT if middle > 90 else (SHOOT, FORWARD)[game.moves % 3 == 0]
    if not memory["turning"] and (stuck or memory["dice"].random() < 0.05):
        memory["turning"], memory["way"] = memory["dice"].randint(2, 10), memory["dice"].choice([TURN_LEFT, TURN_RIGHT])
    if memory["turning"]:
        memory["turning"] -= 1
        return memory["way"]
    memory["walked"] = True
    return FORWARD


def test_damage_and_deaths_cost_the_team_and_pay_the_rivals():
    nothing = np.zeros((4, 5))
    hurt, dead = nothing.copy(), nothing.copy()
    hurt[1, 0] = 50  # player 1 (blue) lost 50 health
    dead[2, :2] = 30, 1  # player 2 (red) lost their last 30 health and died
    assert score(nothing, hurt).tolist() == pytest.approx([0.5, -0.5, 0.5, -0.5])
    assert score(nothing, dead).tolist() == pytest.approx([-1.3, 1.3, -1.3, 1.3])
    assert score(hurt, hurt).tolist() == [0, 0, 0, 0]
    # Two matches side by side: what happens in one does not count in the other.
    assert score(np.zeros((8, 5)), np.vstack([hurt, dead])).tolist() == pytest.approx([0.5, -0.5] * 2 + [-1.3, 1.3] * 2)


def test_everybody_is_alive_when_a_match_starts(match):
    game = match()
    for _ in range(6):
        game.reset()
        assert not any(doom.is_player_dead() for doom in game.players)


def test_a_fight_goes_on_after_the_first_kill_and_both_teams_score(match):
    game, swings, deaths = match(seconds=600), 0, 0
    for _ in range(1500):
        before = game.facts[:, 1].sum()
        _, points, _, _ = game.step(np.array([hunt(game, p, [1, 3] if p % 2 == 0 else [0, 2]) for p in range(4)]))
        assert points[0] == points[2] == -points[1] == -points[3]
        swings += abs(points[0])
        deaths += game.facts[:, 1].sum() - before
        if deaths >= 3:
            break
    assert deaths >= 3 and swings > 3


def test_the_team_that_shoots_gets_the_points(match):
    game, lead = match(seconds=600), 0
    for _ in range(1500):  # only the red team fights
        _, points, _, _ = game.step(np.array([hunt(game, 0, [1, 3]), NOTHING, hunt(game, 2, [1, 3]), NOTHING]))
        lead += points[0]
        if abs(lead) > 3:
            break
    assert lead > 3


def test_shooting_a_teammate_does_nothing(match):
    game, clear_shots = match(seconds=600), 0
    for _ in range(1500):  # the red players hunt each other while the blue team stands still
        moves = [hunt(game, 0, [2]), NOTHING, hunt(game, 2, [0]), NOTHING]
        clear_shots += (moves[0] == SHOOT) + (moves[2] == SHOOT)
        _, points, _, _ = game.step(np.array(moves))
        assert points[0] >= 0, "a red player was hurt, and only their teammate was shooting"
        if clear_shots >= 40:
            break
    assert clear_shots >= 40


def test_rivals_look_white_and_teammates_black_to_every_player(match):
    game, checked = match(seconds=600), {0: 0, 255: 0}
    for _ in range(1500):
        everyone = [[q for q in range(4) if q != p] for p in range(4)]
        pictures, *_ = game.step(np.array([hunt(game, p, everyone[p]) for p in range(4)]))
        for p in range(4):
            for other in everyone[p]:
                label = seen_by(game, p, other)
                if label and label.width >= 16 and label.x > 0 and label.x + label.width < 159:
                    x, y = label.x + label.width // 2, label.y + label.height // 3  # their chest on the 160x120 screen
                    around = game.players[p].get_state().labels_buffer[y - 2 : y + 3, x - 2 : x + 3]
                    if (around == label.value).all():  # nobody stands in front of them
                        shade = 0 if other % 2 == p % 2 else 255
                        assert pictures[p][round(y * 84 / 120), round(x * 84 / 160), 0] == shade
                        checked[shade] += 1
        if min(checked.values()) >= 5:
            break
    assert min(checked.values()) >= 5, checked


def test_a_person_sees_the_red_team_in_red_and_the_blue_team_in_blue(match):
    game, redness = match(seconds=600), {"red": [], "blue": []}
    for _ in range(1500):
        game.step(np.array([hunt(game, p, []) for p in range(4)]))  # walk around without shooting, shots glow orange
        for p in range(4):
            for other in {0, 1, 2, 3} - {p}:
                label, state = seen_by(game, p, other), game.players[p].get_state()
                if label and label.width >= 16:
                    red, _, blue = state.screen_buffer[state.labels_buffer == label.value].mean(axis=0)
                    redness["blue" if other % 2 else "red"].append(red - blue)
        if min(map(len, redness.values())) >= 9:
            break
    assert np.median(redness["red"]) > 0 > np.median(redness["blue"])


def test_a_word_reaches_the_teammate_and_nobody_else(match):
    game = match(talk=True)
    for speaker, listener in ((0, 2), (1, 3), (2, 0), (3, 1)):
        words = [[NOTHING, 6 if p == speaker else 0] for p in range(4)]
        pictures, *_ = game.step(np.array(words))
        heard = [bool(pictures[p][:8].any()) for p in range(4)]
        assert heard == [p == listener for p in range(4)]


def test_words_stay_inside_their_own_match():
    blank = SimpleNamespace(screen_buffer=np.zeros((120, 160, 3), np.uint8), labels=[])
    two_matches = SimpleNamespace(states=[blank] * 8, facts=np.zeros((8, 5)), talk=True, words=np.arange(8))
    assert [read_word(TeamDoom._picture(two_matches, p)) for p in range(8)] == [2, 3, 0, 1, 6, 7, 4, 5]


def test_every_match_paints_its_own_players():
    def body(x, y, category="Player"):
        return SimpleNamespace(object_category=category, object_position_x=x, object_position_y=y, value=1)

    def shades(facts, *labels):
        """What each of 8 players sees when the whole screen is filled by this body."""
        view = SimpleNamespace(
            screen_buffer=np.full((120, 160, 3), 90, np.uint8), labels=labels, labels_buffer=np.ones((120, 160), np.uint8)
        )
        two_matches = SimpleNamespace(states=[view] * 8, facts=facts, words=np.zeros(8, int))
        return [int(TeamDoom._picture(two_matches, p)[50, 40, 0]) for p in range(8)]

    facts = np.zeros((8, 5))  # damage taken, deaths, health, x, y
    facts[:, 2:] = [[100, 500 * p, 0] for p in range(8)]
    facts[4, 3:] = 100, 100  # player 4 is on the red team of the second match
    nobody = [90] * 8
    assert shades(facts, body(100, 100)) == [90, 90, 90, 90, 90, 255, 0, 255]
    assert shades(facts, body(119, 100)) == [90, 90, 90, 90, 90, 255, 0, 255]  # they walked on since this picture
    assert shades(facts, body(100, 160)) == nobody
    assert shades(facts, body(100, 100, "Gore")) == shades(facts, body(100, 100, "Self")) == nobody
    facts[5, 3:] = 100, 132  # a rival stands right next to them
    assert shades(facts, body(100, 112))[6] == 0 and shades(facts, body(100, 120))[6] == 255
    facts[4, 2] = 0  # player 4 just died there, so the body on the screen must be the rival
    assert shades(facts, body(100, 112))[6] == 255
    facts[4:, 2] = 0
    assert shades(facts, body(100, 112)) == nobody


def test_without_talking_the_word_strip_stays_empty(match):
    # Then both versions see exactly the same part of the game, and comparing them only measures the talking.
    pictures, *_ = match().step(np.zeros(4, int))
    assert not any(pictures[p][:8].any() for p in range(4)) and all(pictures[p][8:].any() for p in range(4))


def test_a_match_still_starts_when_another_program_takes_its_port(match, monkeypatch):
    busy = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    busy.bind(("0.0.0.0", 0))
    ports = [[busy.getsockname()[1]], team_doom.free_ports(1)]
    monkeypatch.setattr(team_doom, "free_ports", lambda count: ports.pop(0))
    game = match()
    game.step(np.zeros(4, int))
    assert ports == []  # it had to try again with the second port
    busy.close()


def test_a_match_ends_on_time_and_the_next_one_starts(match):
    game = match(seconds=2)
    ends = []
    for n in range(40):
        pictures, _, over, infos = game.step(np.zeros(4, int))
        assert pictures.shape == (4, 84, 84, 1)
        if over.any():
            assert over.all()
            assert all(i["TimeLimit.truncated"] and i["terminal_observation"].shape == (84, 84, 1) for i in infos)
            ends.append(n)
    assert ends == [16, 33]  # 2 seconds is 70 tics, or 17 moves of 4 tics


@pytest.fixture
def pretend_screen(monkeypatch):
    if not shutil.which("Xvfb"):
        pytest.skip("needs Xvfb, a screen that only exists in memory")
    screen = subprocess.Popen(["Xvfb", ":77", "-screen", "0", "800x600x24", "-nolisten", "tcp"], stderr=subprocess.DEVNULL)
    time.sleep(1)
    monkeypatch.setenv("DISPLAY", ":77")
    yield
    screen.terminate()
    screen.wait()


def test_a_person_can_take_the_first_seat(pretend_screen, match):
    def places():
        return [[doom.get_game_variable(v) for v in (X, Y)] for doom in game.players]

    game = match(person=True)
    before, started = places(), time.time()
    for _ in range(20):
        game.step(np.full(4, FORWARD))
    moved = [math.dist(a, b) > 5 for a, b in zip(before, places())]
    assert not moved[0], "the agent moved the person's player"
    assert any(moved[1:])
    assert time.time() - started > 2, "20 moves take 2.3 seconds in real time, so this ran too fast to play"


def test_the_game_goes_on_for_a_person_when_the_minute_is_up(pretend_screen, match):
    game = match(person=True, seconds=1)
    ends = [n for n in range(30) if game.step(np.zeros(4, int))[2].any()]
    assert ends == [7, 15, 23]  # one second is 8 moves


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


def test_a_person_can_move_and_talk_with_the_keyboard(pretend_screen, match):
    game = match(talk=True, person=True)
    player, quiet = game.players[0], np.zeros((4, 2), int)
    keyboard = Keyboard()

    keyboard.hold("w", True)
    before = [player.get_game_variable(v) for v in (X, Y)]
    for _ in range(6):
        game.step(quiet)
    keyboard.hold("w", False)
    walked = math.dist(before, [player.get_game_variable(v) for v in (X, Y)])
    assert walked > 60, f"holding W for 0.7 seconds only moved the player {walked:.0f} units"

    for key in "1234567":
        keyboard.hold(key, True)
        for _ in range(3):
            pictures, *_ = game.step(quiet)
        keyboard.hold(key, False)
        assert game.words.tolist() == [int(key), 0, 0, 0]
        assert read_word(pictures[2]) == int(key), "the teammate did not hear it"
        game.step(quiet), game.step(quiet)
    assert not game.words.any(), "letting go of the key should mean staying quiet"


def test_talking_and_other_keys_do_not_change_how_a_person_moves(pretend_screen, match):
    game = match(talk=True, person=True)
    keyboard, turned = Keyboard(), {}
    for key in [None, *"1234567", "Shift_L", "Alt_L", "Caps_Lock", "t"]:  # in Doom, Shift runs, Alt sidesteps and T chats
        for pressed in filter(None, (key, "Left")):
            keyboard.hold(pressed, True)
        game.step(np.zeros((4, 2), int))
        before = game.players[0].get_game_variable(vzd.GameVariable.ANGLE)
        for _ in range(3):
            game.step(np.zeros((4, 2), int))
        turned[key] = (game.players[0].get_game_variable(vzd.GameVariable.ANGLE) - before) % 360
        assert game.players[0].get_game_variable(vzd.GameVariable.POSITION_Z) == 0, f"{key} made them jump"
        for pressed in filter(None, (key, "Left")):
            keyboard.hold(pressed, False)
        game.step(np.zeros((4, 2), int))
        if key and not key.isdigit():
            assert game.words[0] == 0, f"{key} said a word"
    assert turned[None] > 20
    assert all(angle == pytest.approx(turned[None], rel=0.25) for angle in turned.values()), turned


def test_a_person_can_move_the_mouse_out_of_the_window(pretend_screen, match):
    game = match(person=True)
    keyboard = Keyboard()
    for _ in range(5):
        game.step(np.zeros(4, int))
    assert keyboard.mouse_is_free()


def test_a_match_keeps_its_settings_to_itself(tmp_path, monkeypatch):
    # Doom saves what a person changes, like "always run". The agents must never start with that.
    monkeypatch.chdir(tmp_path)
    TeamDoom(matches=1).close()
    time.sleep(1)
    assert not list(tmp_path.glob("*.ini"))


def test_people_watching_see_all_four_views(match):
    game = match(smooth=True)
    game.step(np.zeros(4, int))
    assert len(game.frames) == 4 and game.frames[0].shape == (240, 320, 3)


def doom_copies(*whose):
    return len(subprocess.run(["pgrep", *whose, "-f", "vizdoom/vizdoom "], capture_output=True).stdout.split())


def test_closing_a_match_stops_its_four_copies_of_doom():
    mine = "-P", str(os.getpid())
    before = doom_copies(*mine)
    game = TeamDoom(matches=1)
    assert doom_copies(*mine) == before + 4
    game.close()
    time.sleep(1)
    assert doom_copies(*mine) == before


def test_the_terminal_still_shows_what_you_type_after_a_match():
    typing, terminal = pty.openpty()
    one_match = """
import os, subprocess
from games.team_doom import TeamDoom
game = TeamDoom(matches=1)
for doom in subprocess.check_output(["pgrep", "-P", str(os.getpid()), "-f", "vizdoom/vizdoom "], text=True).split():
    print("reads from", os.readlink(f"/proc/{doom}/fd/0"))
game.close()
"""
    ran = subprocess.run([sys.executable, "-c", one_match], cwd=ROOT, stdin=terminal, capture_output=True, text=True)
    assert ran.stdout.count("reads from /dev/null") == 4, ran.stdout + ran.stderr[-500:]  # none of them has the terminal
    assert termios.tcgetattr(terminal)[3] & termios.ECHO
    os.close(typing), os.close(terminal)


def test_a_match_starts_without_any_terminal():
    one_match = f"{sys.executable} -c 'from games.team_doom import TeamDoom; TeamDoom(matches=1).close()' <&-"
    ran = subprocess.run(one_match, shell=True, cwd=ROOT, capture_output=True, text=True)
    assert ran.returncode == 0, ran.stderr[-500:]


class CtrlC:
    """A player of Doom. Ctrl+C is pressed in the middle of their next move, which goes on for a moment."""

    def __init__(self, real):
        self.real, self.moving, self.closed_while_moving = real, False, None

    def __getattr__(self, name):
        return getattr(self.real, name)

    def advance_action(self, tics, look):
        self.moving = True
        _thread.interrupt_main()
        time.sleep(0.3)
        self.real.advance_action(tics, look)
        self.moving = False

    def close(self):
        self.closed_while_moving = self.moving
        if not self.moving:  # Python would crash here
            self.real.close()


def test_closing_after_ctrl_c_waits_for_the_move_to_end():
    game = TeamDoom(matches=1)
    game.reset()
    game.players[3] = CtrlC(game.players[3])
    with pytest.raises(KeyboardInterrupt):
        game.step(np.zeros(4, int))
    game.close()
    assert game.players[3].closed_while_moving is False


PRESS_CTRL_C = "threading.Timer({}, os.kill, (os.getpid(), signal.SIGINT)).start()"
FREEZE = """
import os, signal, threading
import numpy as np
from games.team_doom import TeamDoom

class Asleep:  # this player's moves never arrive, so the other three wait for them inside Doom
    def __init__(self, real): self.real = real
    def set_action(self, buttons): pass
    def advance_action(self, tics, look): pass
    def get_state(self): return self.real.get_state()
    def close(self): self.real.close()

game = TeamDoom(matches=1)
try:
    game.reset()
    game.players[3] = Asleep(game.players[3])
    HAPPENS
    for _ in range(50):
        game.step(np.zeros(4, int))
finally:
    game.close()
"""


@pytest.mark.parametrize(
    "happens, says",
    [
        ("game.patience = 2", "A Doom match froze"),
        (PRESS_CTRL_C.format(1), "KeyboardInterrupt"),
        ("; ".join(PRESS_CTRL_C.format(when) for when in (1, 1.2, 4)), "KeyboardInterrupt"),
    ],
    ids=["waited too long", "Ctrl+C", "Ctrl+C three times"],
)
def test_a_frozen_match_stops_and_cleans_up(happens, says):
    frozen = subprocess.Popen(
        [sys.executable, "-c", FREEZE.replace("HAPPENS", happens)],
        cwd=ROOT, stderr=subprocess.PIPE, text=True, start_new_session=True,
    )
    try:
        _, error = frozen.communicate(timeout=40)
    except subprocess.TimeoutExpired:
        pytest.fail("the program hung")
    finally:
        left = doom_copies("-s", str(frozen.pid))
        subprocess.run(["pkill", "-KILL", "-s", str(frozen.pid)])
    assert says in error
    assert left == 0


def test_ctrl_c_while_a_match_is_starting_ends_it_right_away():
    # The other three players would wait a whole minute for the one that is missing.
    start = f"""
import os, signal, threading
from games.team_doom import TeamDoom
join = TeamDoom._join
TeamDoom._join = lambda game, p: None if p == 3 else join(game, p)
{PRESS_CTRL_C.format(3)}
TeamDoom(matches=1)
"""
    starting = subprocess.Popen(
        [sys.executable, "-c", start], cwd=ROOT, stderr=subprocess.PIPE, text=True, start_new_session=True,
    )
    try:
        _, error = starting.communicate(timeout=30)
    except subprocess.TimeoutExpired:
        pytest.fail("the program hung")
    finally:
        left = doom_copies("-s", str(starting.pid))
        subprocess.run(["pkill", "-KILL", "-s", str(starting.pid)])
    assert "KeyboardInterrupt" in error
    assert left == 0
