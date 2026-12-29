"""2v2 Pong, with and without words."""
from types import SimpleNamespace

import numpy as np
import pytest

from games.team_pong import WORD_ROWS, TeamPong

STAY, UP, DOWN = 0, 1, 2


def read_word(picture):
    """The word in a player's picture. Each has its own place in the strip at the top."""
    lit = np.flatnonzero(picture[4, :, 0])
    return int(lit[0]) // 10 if len(lit) else 0


def play(game, actions, steps):
    for _ in range(steps):
        pictures, *_ = game.step(np.array(actions))
    return pictures


def test_points():
    game = TeamPong(matches=1)
    game.reset()
    rng, lead = np.random.default_rng(0), 0
    for _ in range(600):
        _, points, _, _ = game.step(rng.integers(0, 3, 4))
        assert points[0] == points[2] == -points[1] == -points[3]
        lead += points[0]
    left, right = game.matches[0].getRAM()[[13, 14]].tolist()  # the scoreboard, from the game's own memory
    assert lead == right - left != 0


def test_own_paddle_is_on_the_right():
    for player in range(4):
        still, moved = TeamPong(matches=1), TeamPong(matches=1)
        still.reset()
        moved.reset()
        before = play(still, [STAY] * 4, 6)[player]
        after = play(moved, [UP if p == player else STAY for p in range(4)], 6)[player]
        columns = np.where((before != after)[WORD_ROWS:].any(axis=(0, 2)))[0]
        assert len(columns) and columns.min() > 60, f"player {player} sees their paddle at columns {columns}"


def test_teammates_see_different_pictures():
    pictures = TeamPong(matches=1).reset()
    assert (pictures[0] != pictures[2]).any()
    assert (pictures[1] != pictures[3]).any()


def test_only_the_teammate_hears_a_word():
    game = TeamPong(matches=1, talk=True)
    game.reset()
    quiet = game.step(np.array([[STAY, 0]] * 4))[0]
    game.reset()
    spoken = game.step(np.array([[STAY, 5], [STAY, 0], [STAY, 0], [STAY, 0]]))[0]
    heard = [bool((quiet[p][:WORD_ROWS] != spoken[p][:WORD_ROWS]).any()) for p in range(4)]
    assert heard == [False, False, True, False]


def test_words_stay_in_their_match():
    game = TeamPong(matches=2, talk=True)
    game.reset()
    game.words[:] = np.arange(8)  # each player says their own number
    assert [read_word(view) for m in range(2) for view in game._pictures(m)] == [2, 3, 0, 1, 6, 7, 4, 5]
    game.misled[[0, 2, 5]] = True
    heard = [read_word(view) for m in range(2) for view in game._pictures(m)]
    assert heard == [6, 3, 4, 1, 6, 3, 4, 5], "misled players hear what is meant for the next match"


def test_silent_players_see_what_quiet_ones_see():
    silent, quiet, dice = TeamPong(matches=2), TeamPong(matches=2, talk=True), np.random.default_rng(0)
    assert (silent.reset() == quiet.reset()).all()
    for _ in range(200):
        buttons = dice.integers(0, 3, (8, 1))
        says_nothing = np.hstack([buttons, np.zeros((8, 1), int)])
        assert (silent.step(buttons)[0] == quiet.step(says_nothing)[0]).all()


@pytest.mark.parametrize("talk", [False, True])
def test_players_see_half_the_court(talk):
    game = TeamPong(matches=1, talk=talk)
    game.reset()
    pictures = play(game, [[STAY, 0] if talk else [STAY]] * 4, 3)
    # The court fills rows 14 to 78 of the picture, and a player's own team stands in columns 73 to 75.
    top, bottom = np.s_[14:46, :73], np.s_[46:78, :73]
    for player in (0, 1):
        assert pictures[player][top].any() and not pictures[player][bottom].any()
    for player in (2, 3):
        assert pictures[player][bottom].any() and not pictures[player][top].any()


def test_players_see_their_own_paddle():
    for player in range(4):
        for move in (UP, DOWN):
            still, moved = TeamPong(matches=1, talk=True), TeamPong(matches=1, talk=True)
            still.reset()
            moved.reset()
            before = play(still, [[STAY, 0]] * 4, 8)[player]
            after = play(moved, [[move if p == player else STAY, 0] for p in range(4)], 8)[player]
            assert (before != after)[:, 73:76].any(), f"player {player} cannot see their paddle after move {move}"


def test_matches_do_not_mix():
    game = TeamPong(matches=2)
    game.reset()
    pictures = play(game, [UP, STAY, STAY, STAY] + [STAY] * 4, 6)
    assert pictures.shape == (8, 84, 84, 1)
    assert (pictures[0] != pictures[4]).any()


def test_film_shows_the_words():
    silent, talking = TeamPong(matches=1, talk=True), TeamPong(matches=1, talk=True)
    silent.reset()
    talking.reset()
    silent.step(np.array([[STAY, 0]] * 4))
    talking.step(np.array([[STAY, 0], [STAY, 0], [STAY, 0], [STAY, 7]]))  # player 3: left team, bottom half
    rows, columns, _ = np.where(silent.get_images()[0] != talking.get_images()[0])
    assert len(rows), "the word is not on screen"
    assert columns.max() < 16 and rows.min() > 100, "it should be next to player 3's side of the court"


def test_where_they_see_the_ball():
    def with_ball(row, column):
        screen = np.full((210, 160, 3), (144, 72, 17), np.uint8)
        screen[24:34] = screen[194:] = 236  # the walls are as white as the ball
        screen[row : row + 4, column : column + 2] = 236
        game = TeamPong(matches=1, talk=True)
        game.matches = [SimpleNamespace(getScreenRGB=lambda: screen)]
        return game.sights().tolist()

    # Players 0 and 1 see the top half and 2 and 3 the bottom half. The left team, 1 and 3, sees it mirrored.
    assert with_ball(row=60, column=80) == [2, 2, 0, 0]
    assert with_ball(row=60, column=50) == [1, 3, 0, 0] and with_ball(row=60, column=56) == [2, 2, 0, 0]
    assert with_ball(row=150, column=30) == [0, 0, 1, 3]
    # Next to its own paddles, a team sees the ball in both halves.
    assert with_ball(row=60, column=10) == [1, 3, 0, 3] and with_ball(row=150, column=150) == [3, 0, 3, 1]
    assert with_ball(row=30, column=80) == [0, 0, 0, 0], "no ball, only a wall"


def test_sights_agree_with_the_pictures():
    game, dice, right, wrong = TeamPong(matches=1, talk=True), np.random.default_rng(0), 0, 0
    game.reset()
    real = game.matches[0]
    for _ in range(600):
        play(game, np.stack([dice.integers(3, size=4), np.zeros(4, int)], axis=1), 1)
        screen = real.getScreenRGB()
        without = screen.copy()
        without[34:194][(screen[34:194] == 236).all(axis=2)] = (144, 72, 17)
        pictures = []
        for one in (screen, without):
            game.matches[0] = SimpleNamespace(getScreenRGB=lambda one=one: one)
            pictures.append(np.stack(game._pictures(0)).astype(int))
        visible = abs(pictures[0] - pictures[1]).max(axis=(1, 2, 3)) > 40
        game.matches[0] = SimpleNamespace(getScreenRGB=lambda: screen)
        same = visible == (game.sights() > 0)
        right, wrong = right + same.sum(), wrong + (~same).sum()
        game.matches[0] = real
    assert wrong < 0.03 * right  # only when the ball is exactly on a border
