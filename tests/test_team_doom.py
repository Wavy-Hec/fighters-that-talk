"""2v2 Doom: the red team (players 0 and 2) against the blue team (players 1 and 3)."""
import _thread
import math
import os
import pty
import random
import re
import socket
import subprocess
import sys
import termios
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import vizdoom as vzd

from games import team_doom
from games.common import read_word
from games.team_doom import TeamDoom, team_points, way_to_nearest_rival

ROOT = Path(__file__).parent.parent
# One choice from every row: walk, step sideways, turn, shoot.
NOTHING, FORWARD, TURN_LEFT, TURN_RIGHT, SHOOT = (0, 0, 0, 0), (1, 0, 0, 0), (0, 0, 1, 0), (0, 0, 2, 0), (0, 0, 0, 1)
STAND_STILL = np.array([NOTHING] * 4)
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
    place = [game.players[other].get_game_variable(v) for v in (X, Y)]
    for label in game.players[viewer].get_state().labels:
        # Others see a moving player a few units behind where they really are.
        away = math.dist(place, (label.object_position_x, label.object_position_y))
        if label.object_category == "Player" and away < 16:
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
        closest = max(in_view, key=lambda label: label.width)
        middle = closest.x + closest.width / 2
        return TURN_LEFT if middle < 70 else TURN_RIGHT if middle > 90 else (SHOOT, FORWARD)[game.steps % 3 == 0]
    if not memory["turning"] and (stuck or memory["dice"].random() < 0.05):
        memory["turning"] = memory["dice"].randint(2, 10)
        memory["way"] = memory["dice"].choice([TURN_LEFT, TURN_RIGHT])
    if memory["turning"]:
        memory["turning"] -= 1
        return memory["way"]
    memory["walked"] = True
    return FORWARD


def test_team_points():
    nothing = np.zeros((4, 6))
    hurt, dead = nothing.copy(), nothing.copy()
    hurt[1, 0] = 50  # player 1 (blue) lost 50 health
    dead[2, :2] = 30, 1  # player 2 (red) lost their last 30 health and died
    assert team_points(nothing, hurt).tolist() == pytest.approx([0.5, -0.5, 0.5, -0.5])
    assert team_points(nothing, dead).tolist() == pytest.approx([-1.3, 1.3, -1.3, 1.3])
    assert team_points(hurt, hurt).tolist() == [0, 0, 0, 0]
    # Two matches side by side: what happens in one does not count in the other.
    both = team_points(np.zeros((8, 6)), np.vstack([hurt, dead])).tolist()
    assert both == pytest.approx([0.5, -0.5] * 2 + [-1.3, 1.3] * 2)


def test_several_buttons_at_once(match):
    game = match()
    game.step(np.array([(1, 2, 1, 1), (2, 1, 2, 0), NOTHING, NOTHING]))
    # Forward, back, step left, step right, turn left, turn right, shoot.
    assert game.players[0].get_last_action() == [1, 0, 0, 1, 1, 0, 1]
    assert game.players[1].get_last_action() == [0, 1, 1, 0, 0, 1, 0]
    assert not any(game.players[2].get_last_action())


def test_everybody_starts_alive(match):
    game = match()
    for _ in range(6):
        game.reset()
        assert not any(doom.is_player_dead() for doom in game.players)


def test_match_goes_on_after_a_kill(match):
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


def test_shooting_earns_points(match):
    game, lead = match(seconds=600), 0
    for _ in range(1500):  # only the red team fights
        _, points, _, _ = game.step(np.array([hunt(game, 0, [1, 3]), NOTHING, hunt(game, 2, [1, 3]), NOTHING]))
        lead += points[0]
        if abs(lead) > 3:
            break
    assert lead > 3


def test_teammates_cannot_hurt_each_other(match):
    game, clear_shots = match(seconds=600), 0
    for _ in range(1500):  # the red players hunt each other while the blue team stands still
        moves = [hunt(game, 0, [2]), NOTHING, hunt(game, 2, [0]), NOTHING]
        clear_shots += (moves[0] == SHOOT) + (moves[2] == SHOOT)
        _, points, _, _ = game.step(np.array(moves))
        assert points[0] >= 0, "a red player was hurt, and only their teammate was shooting"
        if clear_shots >= 40:
            break
    assert clear_shots >= 40


def test_rivals_white_teammates_black(match):
    game, checked = match(seconds=600), {0: 0, 255: 0}
    for _ in range(1500):
        everyone = [[q for q in range(4) if q != p] for p in range(4)]
        pictures, *_ = game.step(np.array([hunt(game, p, everyone[p]) for p in range(4)]))
        for p in range(4):
            for other in everyone[p]:
                label = seen_by(game, p, other)
                if label and label.width >= 16 and label.x > 0 and label.x + label.width < 159:
                    x, y = label.x + label.width // 2, label.y + label.height // 3  # their chest
                    around = game.players[p].get_state().labels_buffer[y - 2 : y + 3, x - 2 : x + 3]
                    if (around == label.value).all():  # nobody stands in front of them
                        shade = 0 if other % 2 == p % 2 else 255
                        assert pictures[p][round(y * 84 / 120), round(x * 84 / 160), 0] == shade
                        checked[shade] += 1
        if min(checked.values()) >= 5:
            break
    assert min(checked.values()) >= 5, checked


def test_team_colours(match):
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


def test_only_the_teammate_hears_a_word(match):
    game = match(talk=True)
    for speaker, listener in ((0, 2), (1, 3), (2, 0), (3, 1)):
        pictures, *_ = game.step(np.array([[*NOTHING, 6 if p == speaker else 0] for p in range(4)]))
        assert [read_word(pictures[p]) for p in range(4)] == [6 if p == listener else 0 for p in range(4)]


def test_words_stay_in_their_match():
    blank = SimpleNamespace(screen_buffer=np.zeros((120, 160, 3), np.uint8), labels=[])
    two_matches = SimpleNamespace(states=[blank] * 8, facts=np.zeros((8, 6)), told=False, words=np.arange(8))
    assert [read_word(TeamDoom._picture(two_matches, p)) for p in range(8)] == [2, 3, 0, 1, 6, 7, 4, 5]


def test_no_words_without_talk(match):
    pictures, *_ = match().step(STAND_STILL)
    assert not pictures[:, :8].any() and all(picture[8:].any() for picture in pictures)


@pytest.mark.parametrize(
    "facing, direction, word",
    [(90, 90, 4), (90, 115, 4), (90, 65, 4), (90, 140, 3), (90, 180, 2), (90, 250, 1), (90, 40, 5), (90, 0, 6),
     (90, 300, 7), (350, 10, 4), (10, 350, 4)],
)
def test_way_to_nearest_rival(facing, direction, word):
    match = np.zeros((4, 6))  # damage taken, deaths, health, x, y, angle
    match[:, 2] = 100
    match[0, 5] = facing
    match[1, 3:5] = 300 * math.cos(math.radians(direction)), 300 * math.sin(math.radians(direction))
    match[2, 3:5] = 10, 10  # the teammate is closer, but is not a rival
    match[3, 3:5] = 0, -5000
    assert way_to_nearest_rival(match, 0) == word


def test_way_to_dead_rivals():
    match = np.zeros((4, 6))
    match[1, 3:5], match[3, 3:5] = (300, 0), (0, 500)  # player 0 looks at player 1, and player 3 is on the left
    match[:, 2] = 100, 0, 100, 100
    assert way_to_nearest_rival(match, 0) == 2
    match[3, 2] = 0
    assert way_to_nearest_rival(match, 0) == 0


def test_told_team_hears_where_rivals_are(match):
    game, places = match(told=True, seconds=600), {3: [], 4: [], 5: []}
    for _ in range(1500):
        pictures, *_ = game.step(np.array([hunt(game, p, []) for p in range(4)]))
        for p in range(4):
            rivals = [q for q in (1 - p % 2, 3 - p % 2) if game.facts[q, 2] > 0]
            nearest = min(rivals, key=lambda q: math.dist(game.facts[q, 3:5], game.facts[p, 3:5]), default=None)
            label = seen_by(game, p, nearest) if nearest is not None else None
            if label:
                places[read_word(pictures[p])].append(label.x + label.width / 2)
        if min(map(len, places.values())) >= 5:
            break
    # The screen is 160 wide and shows 90 degrees. Straight ahead is 51 of those, so about 41 to 118.
    assert max(places[3]) < 48 and min(places[4]) > 34 and max(places[4]) < 125 and min(places[5]) > 111, places


def test_painting_the_right_players():
    def body(x, y, category="Player"):
        return SimpleNamespace(object_category=category, object_position_x=x, object_position_y=y, value=1)

    def shades(facts, *labels):
        """What each of 8 players sees when the whole screen is filled by this body."""
        screen, pixels = np.full((120, 160, 3), 90, np.uint8), np.ones((120, 160), np.uint8)
        view = SimpleNamespace(screen_buffer=screen, labels=labels, labels_buffer=pixels)
        two_matches = SimpleNamespace(states=[view] * 8, facts=facts, told=False, words=np.zeros(8, int))
        return [int(TeamDoom._picture(two_matches, p)[50, 40, 0]) for p in range(8)]

    facts = np.zeros((8, 6))  # damage taken, deaths, health, x, y, angle
    facts[:, 2:5] = [[100, 500 * p, 0] for p in range(8)]
    facts[4, 3:5] = 100, 100  # player 4 is on the red team of the second match
    nobody = [90] * 8
    assert shades(facts, body(100, 100)) == [90, 90, 90, 90, 90, 255, 0, 255]
    assert shades(facts, body(119, 100)) == [90, 90, 90, 90, 90, 255, 0, 255]  # they walked on since this picture
    assert shades(facts, body(100, 160)) == nobody
    assert shades(facts, body(100, 100, "Gore")) == shades(facts, body(100, 100, "Self")) == nobody
    facts[5, 3:5] = 100, 132  # a rival stands right next to them
    assert shades(facts, body(100, 112))[6] == 0 and shades(facts, body(100, 120))[6] == 255
    facts[4, 2] = 0  # player 4 just died there, so the body on the screen must be the rival
    assert shades(facts, body(100, 112))[6] == 255
    facts[4:, 2] = 0
    assert shades(facts, body(100, 112)) == nobody


def test_everybody_knows_the_teams(match, monkeypatch, tmp_path):
    settings = TeamDoom._settings

    def mixed_up(game, p):
        """This can also happen by itself, on a busy computer."""
        doom = settings(game, p)
        doom.add_game_args(f"+name Nobody +team 0 +logfile {tmp_path}/{p}.txt")
        return doom

    monkeypatch.setattr(TeamDoom, "_settings", mixed_up)
    game = match()
    for p, doom in enumerate(game.players):
        for number in range(4):
            doom.send_game_command(f"playerinfo {number}")
        game.step(STAND_STILL)
        teams = dict(re.findall(r"Name: (\w+)\n +Team: (\w+)", (tmp_path / f"{p}.txt").read_text()))
        assert teams == {"Player0": "Red", "Player1": "Blue", "Player2": "Red", "Player3": "Blue"}


def test_warning_when_the_programs_disagree(match):
    class OneMoreKill:
        """A Doom program that has counted one more kill than the others."""

        def __init__(self, doom):
            self.doom = doom

        def __getattr__(self, name):
            return getattr(self.doom, name)

        def get_game_variable(self, variable):
            return self.doom.get_game_variable(variable) + 1

    game = match()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        game.reset()  # everybody agrees
    game.players[2] = OneMoreKill(game.players[2])
    with pytest.warns(UserWarning, match="disagree"):
        game.reset()


def test_port_already_taken(match, monkeypatch):
    busy = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    busy.bind(("0.0.0.0", 0))
    ports = [[busy.getsockname()[1]], team_doom.free_ports(1)]
    monkeypatch.setattr(team_doom, "free_ports", lambda count: ports.pop(0))
    game = match()
    game.step(STAND_STILL)
    assert ports == []  # it had to try again with the second port
    busy.close()


def test_match_length(match):
    game = match(seconds=2)
    ends = []
    for n in range(40):
        pictures, _, over, infos = game.step(STAND_STILL)
        assert pictures.shape == (4, 84, 84, 1)
        if over.any():
            assert over.all()
            assert all(i["TimeLimit.truncated"] and i["terminal_observation"].shape == (84, 84, 1) for i in infos)
            ends.append(n)
    assert ends == [16, 33]  # 2 seconds is 70 tics, or 17 steps of 4 tics


def test_no_settings_file_is_left(tmp_path, monkeypatch):
    # Doom saves what a person changes, like "always run". The agents must never start with that.
    monkeypatch.chdir(tmp_path)
    TeamDoom(matches=1).close()
    time.sleep(1)
    assert not list(tmp_path.glob("*.ini"))


def test_film_shows_four_views(match):
    game = match(smooth=True)
    game.step(STAND_STILL)
    assert len(game.frames) == 4 and game.frames[0].shape == (240, 320, 3)


def doom_copies(*whose):
    return len(subprocess.run(["pgrep", *whose, "-f", "vizdoom/vizdoom "], capture_output=True).stdout.split())


def test_closing_stops_doom():
    mine = "-P", str(os.getpid())
    before = doom_copies(*mine)
    game = TeamDoom(matches=1)
    assert doom_copies(*mine) == before + 4
    game.close()
    time.sleep(1)
    assert doom_copies(*mine) == before


def test_terminal_still_shows_typing():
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
    assert ran.stdout.count("reads from /dev/null") == 4, ran.stdout + ran.stderr[-500:]
    assert termios.tcgetattr(terminal)[3] & termios.ECHO
    os.close(typing)
    os.close(terminal)


def test_doom_prints_nothing():
    one_match = "from games.team_doom import TeamDoom; TeamDoom(matches=1).close(); print('done')"
    ran = subprocess.run([sys.executable, "-c", one_match], cwd=ROOT, capture_output=True, text=True)
    assert ran.stdout == "done\n" and ran.stderr == ""


class CtrlC:
    """A player of Doom. Ctrl+C is pressed in the middle of their next step, which goes on for a moment."""

    def __init__(self, real):
        self.real, self.busy, self.closed_while_busy = real, False, None

    def __getattr__(self, name):
        return getattr(self.real, name)

    def advance_action(self, tics, look):
        self.busy = True
        _thread.interrupt_main()
        time.sleep(0.3)
        self.real.advance_action(tics, look)
        self.busy = False

    def close(self):
        self.closed_while_busy = self.busy
        if not self.busy:  # Python would crash here
            self.real.close()


def test_closing_waits_for_the_step():
    game = TeamDoom(matches=1)
    game.reset()
    game.players[3] = CtrlC(game.players[3])
    with pytest.raises(KeyboardInterrupt):
        game.step(STAND_STILL)
    game.close()
    assert game.players[3].closed_while_busy is False


def error_of(program):
    """Run a program. It has to end by itself, and take its copies of Doom along."""
    running = subprocess.Popen(
        [sys.executable, "-c", program], cwd=ROOT, stderr=subprocess.PIPE, text=True, start_new_session=True
    )
    try:
        _, error = running.communicate(timeout=40)
    except subprocess.TimeoutExpired:
        pytest.fail("the program hung")
    finally:
        left = doom_copies("-s", str(running.pid))
        subprocess.run(["pkill", "-KILL", "-s", str(running.pid)])
    assert left == 0
    return error


CTRL_C = "threading.Timer({}, os.kill, (os.getpid(), signal.SIGINT)).start()"
FREEZE = """
import os, signal, threading
import numpy as np
from games.team_doom import TeamDoom

class Asleep:  # this player never takes a step, so the other three wait for them inside Doom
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
        game.step(np.zeros((4, 4), int))
finally:
    game.close()
"""


@pytest.mark.parametrize(
    "happens, says",
    [
        ("game.patience = 2", "A Doom match froze"),
        (CTRL_C.format(1), "KeyboardInterrupt"),
        ("; ".join(CTRL_C.format(when) for when in (1, 1.2, 4)), "KeyboardInterrupt"),
    ],
    ids=["waited too long", "Ctrl+C", "Ctrl+C three times"],
)
def test_frozen_match(happens, says):
    assert says in error_of(FREEZE.replace("HAPPENS", happens))


def test_ctrl_c_while_starting():
    # The other three players would wait a whole minute for the one that is missing.
    assert "KeyboardInterrupt" in error_of(f"""
import os, signal, threading
from games.team_doom import TeamDoom
join = TeamDoom._join
TeamDoom._join = lambda game, p: None if p == 3 else join(game, p)
{CTRL_C.format(3)}
TeamDoom(matches=1)
""")
