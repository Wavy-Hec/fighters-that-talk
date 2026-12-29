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
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import vizdoom as vzd

from games import team_doom
from games.common import read_word
from games.team_doom import BLUE, RED, WHITE, YELLOW, TeamDoom, own_points, team_points, turn_to

ROOT = Path(__file__).parent.parent
# One choice from every row: walk, step sideways, turn, shoot.
NOTHING, FORWARD, TURN_LEFT, TURN_RIGHT, SHOOT = (0, 0, 0, 0), (1, 0, 0, 0), (0, 0, 1, 0), (0, 0, 2, 0), (0, 0, 0, 1)
STAND_STILL = np.array([NOTHING] * 4)
X, Y = vzd.GameVariable.POSITION_X, vzd.GameVariable.POSITION_Y


@pytest.fixture
def match():
    games = []

    def start(**options):
        np.random.seed(0)  # so that the players start at the same places every time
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
    nothing = np.zeros((4, 7))
    hurt, dead = nothing.copy(), nothing.copy()
    hurt[1, 0] = 50  # player 1 (blue) lost 50 health
    dead[2, :2] = 30, 1  # player 2 (red) lost their last 30 health and died
    assert team_points(nothing, hurt).tolist() == pytest.approx([0.5, -0.5, 0.5, -0.5])
    assert team_points(nothing, dead).tolist() == pytest.approx([-1.3, 1.3, -1.3, 1.3])
    assert team_points(hurt, hurt).tolist() == [0, 0, 0, 0]
    # Two matches side by side: what happens in one does not count in the other.
    both = team_points(np.zeros((8, 7)), np.vstack([hurt, dead])).tolist()
    assert both == pytest.approx([0.5, -0.5] * 2 + [-1.3, 1.3] * 2)


def test_own_points():
    before = np.arange(8 * 7, dtype=float).reshape(8, 7)
    after = before.copy()
    after[4, 6] += 120  # player 4 dealt 120 damage
    after[5, :2] += 120, 1  # to player 5, who died
    after[7, 6] += 10  # and player 7 dealt 10
    after[4, 0] += 10  # to player 4
    assert own_points(before, after).tolist() == pytest.approx([0, 0, 0, 0, 1.2, 0, 0, 0.1])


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


def test_every_start_is_different():
    places = set()
    for _ in range(3):
        games = TeamDoom(matches=2)
        games.reset()
        places |= {str(sorted(match[:, 3:5].tolist())) for match in (games.facts[:4], games.facts[4:])}
        games.close()
    assert len(places) > 3, "in several of these six matches, the players appeared at the same places"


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
    game, lead, own = match(seconds=600), 0, np.zeros(4)
    for _ in range(1500):  # only the red team fights
        _, points, _, _ = game.step(np.array([hunt(game, 0, [1, 3]), NOTHING, hunt(game, 2, [1, 3]), NOTHING]))
        lead += points[0]
        own += game.own_points
        assert (game.own_points[[1, 3]] == 0).all(), "the blue team did nothing"
        if abs(lead) > 3 and own[[0, 2]].all():
            break
    assert lead > 3
    assert min(own[[0, 2]]) > 0, "both red players hit somebody, and learn from that"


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
                pixels = state.screen_buffer[state.labels_buffer == label.value] if label else []
                if len(pixels) >= 100:  # large enough, and not behind somebody else
                    red, _, blue = pixels.mean(axis=0)
                    redness["blue" if other % 2 else "red"].append(red - blue)
        if min(map(len, redness.values())) >= 9:
            break
    assert np.median(redness["red"]) > 0 > np.median(redness["blue"])


def test_only_the_teammate_hears_a_word(match):
    game = match(hears="words")
    for speaker, listener in ((0, 2), (1, 3), (2, 0), (3, 1)):
        pictures, *_ = game.step(np.array([[*NOTHING, 6 if p == speaker else 0] for p in range(4)]))
        assert [read_word(pictures[p]) for p in range(4)] == [6 if p == listener else 0 for p in range(4)]


def test_words_stay_in_their_match():
    matches = PretendMatches(hears="words")
    matches.words = np.arange(8)
    assert [read_word(matches._picture(p)) for p in range(8)] == [2, 3, 0, 1, 6, 7, 4, 5]


def test_no_words_without_talk(match):
    pictures, *_ = match().step(STAND_STILL)
    assert not pictures[:, :8].any() and all(picture[12:].any() for picture in pictures)


class PretendMatches(TeamDoom):
    """Two matches without Doom. Every player looks north, and sees the bodies that `show` puts on their screen."""

    def __init__(self, hears="nothing"):
        self.num_envs, self.hears, self.words, self.pings = 8, hears, np.zeros(8, int), [None] * 8
        self.facts = np.zeros((8, 7))
        self.facts[:, 2] = 100
        self.facts[:, 3:5] = [[1000 * p, 0] for p in range(8)]
        self.facts[:, 5] = 90
        self.at_the_start, self.steps, self.length = self.facts, 0, 525
        self.states = [SimpleNamespace(
            screen_buffer=np.full((120, 160, 3), 90, np.uint8),
            labels_buffer=np.ones((120, 160), np.uint8),
            labels=[],
        ) for _ in range(8)]

    def _read(self):
        pass

    def show(self, viewer, x, y, category="Player", screen_x=80, width=0):
        self.states[viewer].labels.append(SimpleNamespace(
            object_category=category, object_position_x=x, object_position_y=y, value=1, x=screen_x, width=width))


def test_where_they_see_a_rival():
    matches = PretendMatches()
    matches.show(1, 0, 0, screen_x=58)  # player 1 sees player 0 just left of the middle quarter of a screen of 160,
    matches.show(2, 1000, 0, screen_x=70, width=20)  # player 2 sees player 1 straight ahead,
    matches.show(3, 2000, 0, screen_x=102)  # player 3 sees player 2 just right of it,
    matches.show(4, 6000, 0)  # player 4 only sees their teammate,
    matches.show(5, 4000, 0, screen_x=10, width=8)  # player 5 sees a small rival on the left
    matches.show(5, 6000, 0, screen_x=120, width=30)  # and a large one on the right,
    matches.states[6].screen_buffer = np.zeros((480, 640, 3), np.uint8)  # and player 6 has a person's large screen
    matches.show(6, 5000, 0, screen_x=300, width=40)
    assert matches.sights().tolist() == [0, 1, 2, 3, 0, 3, 2, 0]


def sides(matches):
    """On which side every player of the second match sees the white block of a ping."""
    for state in matches.states:
        state.labels_buffer[:] = 0  # so that nobody is painted white
    pictures = matches._look()
    assert not pictures[:, :8].any() and (pictures[:4, 12:] == 90).all(), "nobody pinged in the first match"
    white = pictures[4:, 12:, :, 0] == 255
    left, right = white[:, 28:37, 8:14].all(axis=(1, 2)), white[:, 28:37, 70:76].all(axis=(1, 2))
    assert (white.sum(axis=(1, 2)) == 9 * 6 * (left | right)).all(), "nothing else is white"
    return ["left" if on_left else "right" if on_right else "" for on_left, on_right in zip(left, right)]


def ping_on_the_left():
    """Player 6 sees player 5 and pings them for player 4, who has to turn to the left to see them."""
    matches = PretendMatches(hears="pings")
    matches.facts[4:, 3:5] = (700, 200), (400, 200), (700, 1000), (1000, 200)
    matches.show(6, 400, 200, screen_x=60)
    matches.words[6] = 1
    return matches


def test_ping_shows_on_which_side_the_rival_is():
    matches = ping_on_the_left()
    assert sides(matches) == ["left", "", "", ""]
    matches.show(6, 1000, 200, screen_x=30, width=100)
    assert sides(matches) == ["right", "", "", ""], "the middle of player 7 is closer to where the teammate aims"


def test_who_can_ping_whom():
    matches = ping_on_the_left()
    matches.facts[6, 2] = 0
    assert sides(matches) == ["left", "", "", ""], "players who have just died can still ping"
    matches = ping_on_the_left()
    matches.words[6] = 0
    assert sides(matches) == [""] * 4, "nobody pinged"
    matches.words[5] = 1
    assert sides(matches) == [""] * 4, "player 5 pings, but sees nobody"
    matches.words[5], matches.words[6] = 0, 1
    matches.states[6].labels.clear()
    matches.show(6, 700, 200)
    assert sides(matches) == [""] * 4, "you cannot ping your teammate"


def test_a_word_is_not_a_ping():
    matches = ping_on_the_left()
    matches.hears = "words"
    assert read_word(matches._look()[4]) == 1 and matches.pings == [None] * 8


def test_ping_stays_for_3_seconds():
    matches = ping_on_the_left()
    sides(matches)
    matches.steps = 10
    assert sides(matches) == ["left", "", "", ""], "player 6 pings again, so the 3 seconds start again"
    matches.words[6], matches.facts[5, 3:5] = 0, (1000, 200)
    matches.steps = 35
    assert sides(matches) == ["left", "", "", ""], "it shows where the rival was, not where they are now"
    matches.steps = 36
    assert sides(matches) == [""] * 4


def test_the_next_ping_replaces_the_last_one():
    matches = ping_on_the_left()
    sides(matches)
    matches.facts[5, 3:5] = 1000, 200
    matches.states[6].labels.clear()
    matches.show(6, 1000, 200)
    assert sides(matches) == ["right", "", "", ""], "the rival has moved to the other side"


def test_ping_ends_when_that_rival_dies():
    matches = ping_on_the_left()
    sides(matches)
    matches.words[6], matches.facts[7, 2] = 0, 0
    assert sides(matches) == ["left", "", "", ""], "the other rival died"
    matches.facts[5, 2] = 0
    assert sides(matches) == [""] * 4
    matches.facts[5, 2] = 100
    assert sides(matches) == [""] * 4, "they are back, but at another place"


def test_when_a_ping_is_hidden():
    matches = ping_on_the_left()
    sides(matches)
    matches.words[6] = 0  # from here on, it is still the same ping
    matches.show(4, 1000, 200)
    assert sides(matches) == [""] * 4, "player 4 sees a rival, and should not turn away from them"
    matches.states[4].labels.clear()
    matches.show(4, 700, 1000)  # now they only see their teammate
    for facing, side in {154: "left", 156: "", 204: "", 206: "right"}.items():  # that place is at 180 degrees
        matches.facts[4, 5] = facing
        assert sides(matches) == [side, "", "", ""], "within 25 degrees, player 4 already looks that way"
    matches.hide_pings = True
    assert sides(matches) == [""] * 4, "nobody sees pings while a team trains"


def test_ping_from_a_larger_screen():
    matches = ping_on_the_left()
    matches.states[6] = SimpleNamespace(  # player 6 is a person
        screen_buffer=np.full((600, 800, 3), 90, np.uint8), labels_buffer=np.ones((600, 800), np.uint8), labels=[])
    matches.show(6, 400, 200, screen_x=100)
    matches.show(6, 1000, 200, screen_x=390)
    assert sides(matches) == ["right", "", "", ""], "player 7 is in the middle of an 800 pixels wide screen"


def test_turning_to_the_side_of_a_ping_finds_the_rival(match):
    game, found = match(hears="pings", seconds=600), 0

    def ping():
        """As if player 2 always pinged player 1, even without seeing them."""
        game.pings[0] = 1, game.facts[1, 3:5], game.steps + 1

    game._ping = ping
    for _ in range(40):
        pictures = game.reset()
        for _ in range(25):  # a full turn takes about 25 steps
            left, right = (pictures[0, 40:49, 8:14] == 255).all(), (pictures[0, 40:49, 70:76] == 255).all()
            if not left and not right:
                break
            pictures, *_ = game.step(np.array([TURN_LEFT if left else TURN_RIGHT, NOTHING, NOTHING, NOTHING]))
        assert not left and not right, "the ping never went away, so it must be on the wrong side"
        found += seen_by(game, 0, 1) is not None
        if found == 3:
            break
    assert found == 3, "sometimes a crate hides the rival, but not that often"


@pytest.mark.parametrize("facing, direction, turn", [
    (90, 90, 0), (90, 180, 90), (90, 0, -90), (90, 271, -179), (350, 10, 20), (10, 350, -20),
])
def test_turn_to(facing, direction, turn):
    player = np.array([0, 0, 100, 50, 70, facing])  # damage taken, deaths, health, x, y, angle
    place = 50 + 300 * math.cos(math.radians(direction)), 70 + 300 * math.sin(math.radians(direction))
    assert turn_to(player, place) == pytest.approx(turn)


def marker_in(picture, brightness=255):
    """The middle column of the marker with this brightness, or None if there is no such marker."""
    lit = np.flatnonzero(picture[10, :, 0] == brightness)
    return lit.mean() if len(lit) else None


def test_marker_shows_the_teammate():
    matches = PretendMatches()
    matches.facts[4, 3:5] = 0, 0  # and player 6 is their teammate
    for x, y, column in ((0, 500, 41.5), (-500, 0, 22.5), (500, 0, 60.5), (-1, -500, 3.5), (1, -500, 79.5)):
        matches.facts[6, 3:5] = x, y
        assert marker_in(matches._picture(4)) == pytest.approx(column, abs=1)
    matches.facts[6, 2] = 0
    assert marker_in(matches._picture(4)) is None, "the teammate is dead"


def test_grey_marker_shows_which_way_the_teammate_looks():
    matches = PretendMatches(hears="words")
    matches.facts[4, 3:5], matches.facts[6, 3:5] = (0, 0), (-300, 0)  # player 6, the teammate, is on the left
    for facing, column in {90: 41.5, 0: 60.5, 180: None}.items():  # ahead, to the right, and left: white covers grey
        matches.facts[6, 5] = facing
        picture = matches._picture(4)
        assert marker_in(picture) == pytest.approx(22.5, abs=1)
        assert marker_in(picture, 128) == pytest.approx(column, abs=1)
    matches.facts[6, 5] = 0
    for hears in ("nothing", "pings"):
        matches.hears = hears
        assert marker_in(matches._picture(4), 128) is None, "only words need it"
    matches.hears, matches.facts[6, 2] = "words", 0
    assert marker_in(matches._picture(4), 128) is None, "the teammate is dead"


def test_marker_agrees_with_the_screen(match):
    game, checked = match(seconds=600), 0
    for _ in range(1500):
        pictures, *_ = game.step(np.array([hunt(game, p, []) for p in range(4)]))
        for p in range(4):
            label = seen_by(game, p, (p + 2) % 4)
            if label and label.x > 0 and label.x + label.width < 159:
                to_the_right = math.degrees(math.atan((label.x + label.width / 2 - 80) / 80))
                assert marker_in(pictures[p]) == pytest.approx(41.5 + to_the_right / 180 * 38, abs=3)
                checked += 1
        if checked >= 20:
            break
    assert checked >= 20


def test_painting_the_right_players():
    def shades(x, y, category="Player"):
        """What each of the 8 players sees when the whole screen is filled by the body in this place."""
        for viewer in range(8):
            matches.states[viewer].labels.clear()
            matches.show(viewer, x, y, category)
        return [int(matches._picture(p)[50, 40, 0]) for p in range(8)]

    matches, nobody = PretendMatches(), [90] * 8
    matches.facts[4, 3:5] = 100, 100  # player 4 is on the red team of the second match
    assert shades(100, 100) == [90, 90, 90, 90, 90, 255, 0, 255]
    assert shades(119, 100) == [90, 90, 90, 90, 90, 255, 0, 255]  # they walked on since this picture
    assert shades(100, 160) == nobody
    assert shades(100, 100, "Gore") == shades(100, 100, "Self") == nobody
    matches.facts[5, 3:5] = 100, 132  # a rival stands right next to them
    assert shades(100, 112)[6] == 0 and shades(100, 120)[6] == 255
    matches.facts[4, 2] = 0  # player 4 just died there, so the body on the screen must be the rival
    assert shades(100, 112)[6] == 255
    matches.facts[4:, 2] = 0
    assert shades(100, 112) == nobody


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


def test_warning_for_every_match_in_which_the_programs_disagree(monkeypatch, capsys):
    matches, kills = PretendMatches(), np.array([3, 3, 3, 3, 5, 5, 5, 5])  # two matches can have different kills
    matches.players = [SimpleNamespace(get_game_variable=lambda _, p=p: kills[p]) for p in range(8)]
    monkeypatch.setattr(matches, "_restart", lambda: kills.fill(0))  # like Doom does
    monkeypatch.setattr(matches, "_look", lambda: None)
    matches.reset()
    assert capsys.readouterr().err == ""
    for _ in range(2):
        kills[:] = 3, 3, 3, 3, 5, 5, 6, 5
        matches.reset()
        assert "disagree" in capsys.readouterr().err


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


def test_film_shows_a_map_and_four_views(match):
    game = match(smooth=True)
    game.step(STAND_STILL)
    assert len(game.frames) == 4 and game.frames[0].shape == (240 + 240, 320, 3)
    for top, left in ((240, 0), (240, 160), (360, 0), (360, 160)):
        below_the_colour = game.frames[0][top + 6, left : left + 160]
        assert (below_the_colour == 255).all(axis=1).any(), "there is no marker for the teammate"
    assert {tuple(colour) for colour in game.frames[0][20:220].reshape(-1, 3)} >= {RED, BLUE}


def test_film_moves_with_every_tic(match):
    game = match(smooth=True)
    for _ in range(3):
        game.step(np.array([FORWARD] * 4))
    maps = [frame[20:220] for frame in game.frames]
    assert all((one != next_one).any() for one, next_one in zip(maps, maps[1:]))


def test_points_so_far():
    matches = PretendMatches()
    matches.facts[:, 0], matches.facts[:, 1] = 50, 2  # left over from the match before
    matches.at_the_start = matches.facts.copy()
    matches.facts[5, :2] += 120, 1  # in the second match, a blue player is shot dead
    matches.facts[6, 0] += 30  # and a red one is hit
    assert [matches.points_so_far(0), matches.points_so_far(4)] == [(0, 0), (2.2, 0.3)]


def test_film_shows_what_players_hear():
    def view():
        """What the film shows of player 4, who is in the second match."""
        return matches.get_images()[1][240:360, :160]

    def marker(colour):
        columns = np.flatnonzero((view()[4:20, 30:] == colour).all(axis=2).any(axis=0)) + 30
        return columns.mean() if len(columns) else None

    def ping():
        columns = np.flatnonzero((view() == YELLOW).all(axis=2).any(axis=0))
        return None if not len(columns) else "left" if columns.max() < 40 else "right" if columns.min() > 120 else "?"

    def text():
        """If something is written in the view of player 6, the teammate."""
        return (matches.get_images()[1][360 + 13 : 360 + 40, 5:60] == WHITE).all(axis=2).any()

    matches = PretendMatches(hears="pings")
    matches.facts[4:7, 3:5] = (700, 200), (400, 200), (1000, 200)
    matches.words[6] = 1
    matches._look()
    assert marker(WHITE) == pytest.approx(80 + 37, abs=1), "the teammate is on the right"
    assert not ping() and not text(), "they press the button, but they see nobody"
    matches.show(6, 400, 200)
    matches._look()
    assert ping() == "left" and text()
    matches.facts[4, 5] = 270
    assert ping() == "right", "player 4 looks the other way now"
    matches.facts[4, 5] = 180
    assert not ping(), "the film shows no block that the agents do not see"
    matches.facts[4, 5] = 90
    matches.words[6] = 0
    assert ping() == "left" and not text(), "a ping stays for a while"
    matches.hears, matches.pings[4] = "words", None
    matches.words[6] = 3
    assert not ping() and text(), "a word can mean anything"
    matches.facts[6, 5] = 0
    assert marker((128, 128, 128)) == pytest.approx(80 + 37, abs=1), "the teammate looks to the right"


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
