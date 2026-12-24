"""2v2 Pong: four players, two teams, and optionally one word at a time between teammates."""
import numpy as np

from games.common import read_word
from games.team_pong import WORD_ROWS, TeamPong

STAY, UP, DOWN = 0, 1, 2


def play(game, actions, steps):
    for _ in range(steps):
        pictures, points, over, _ = game.step(np.array(actions))
    return pictures


def test_teammates_share_points_and_rivals_lose_the_same():
    game = TeamPong(matches=1)
    game.reset()
    rng, lead = np.random.default_rng(0), 0
    for _ in range(600):
        _, points, _, _ = game.step(rng.integers(0, 3, 4))
        assert points[0] == points[2] == -points[1] == -points[3]
        lead += points[0]
    left, right = game.matches[0].getRAM()[[13, 14]].tolist()  # the scoreboard, from the game's own memory
    assert lead == right - left != 0


def test_every_player_sees_their_own_paddle_move_on_the_right():
    for seat in range(4):
        still, moved = TeamPong(matches=1), TeamPong(matches=1)
        still.reset(), moved.reset()
        before = play(still, [STAY] * 4, 6)[seat]
        after = play(moved, [UP if s == seat else STAY for s in range(4)], 6)[seat]
        columns = np.where((before != after)[WORD_ROWS:].any(axis=(0, 2)))[0]
        assert len(columns) and columns.min() > 60, f"player {seat} sees their paddle at columns {columns}"


def test_teammates_can_tell_themselves_apart():
    pictures = TeamPong(matches=1).reset()
    assert (pictures[0] != pictures[2]).any()
    assert (pictures[1] != pictures[3]).any()


def test_a_word_reaches_the_teammate_and_nobody_else():
    game = TeamPong(matches=1, talk=True)
    game.reset()
    quiet = game.step(np.array([[STAY, 0]] * 4))[0]
    game.reset()
    spoken = game.step(np.array([[STAY, 5], [STAY, 0], [STAY, 0], [STAY, 0]]))[0]
    heard = [bool((quiet[p][:WORD_ROWS] != spoken[p][:WORD_ROWS]).any()) for p in range(4)]
    assert heard == [False, False, True, False]


def test_words_stay_inside_their_own_match():
    game = TeamPong(matches=2, talk=True)
    game.reset()
    game.words[:] = np.arange(8).reshape(2, 4)  # everyone says their own number
    assert [read_word(view) for m in range(2) for view in game._pictures(m)] == [2, 3, 0, 1, 6, 7, 4, 5]


def test_talkers_each_see_only_half_the_court():
    game = TeamPong(matches=1, talk=True)
    game.reset()
    pictures = play(game, [[STAY, 0]] * 4, 3)
    # The court fills rows 14 to 78 of the picture, so the halves meet at row 46. Columns 0 to 72
    # hold everything except the player's own team, which stands at columns 73 to 75.
    top, bottom = np.s_[14:46, :73], np.s_[46:78, :73]
    for player in (0, 1):
        assert pictures[player][top].any() and not pictures[player][bottom].any()
    for player in (2, 3):
        assert pictures[player][bottom].any() and not pictures[player][top].any()


def test_talkers_always_see_their_own_paddle():
    for player in range(4):
        for move in (UP, DOWN):
            still, moved = TeamPong(matches=1, talk=True), TeamPong(matches=1, talk=True)
            still.reset(), moved.reset()
            before = play(still, [[STAY, 0]] * 4, 8)[player]
            after = play(moved, [[move if p == player else STAY, 0] for p in range(4)], 8)[player]
            assert (before != after)[:, 73:76].any(), f"player {player} cannot see their paddle after move {move}"


def test_matches_run_side_by_side_without_mixing():
    game = TeamPong(matches=2)
    game.reset()
    pictures = play(game, [UP, STAY, STAY, STAY] + [STAY] * 4, 6)
    assert pictures.shape == (8, 84, 84, 1)
    assert (pictures[0] != pictures[4]).any()


def test_people_watching_can_see_what_each_player_says():
    silent, talking = TeamPong(matches=1, talk=True), TeamPong(matches=1, talk=True)
    silent.reset(), talking.reset()
    silent.step(np.array([[STAY, 0]] * 4))
    talking.step(np.array([[STAY, 0], [STAY, 0], [STAY, 0], [STAY, 7]]))  # player 3: left team, bottom half
    rows, columns, _ = np.where(silent.get_images()[0] != talking.get_images()[0])
    assert len(rows), "the word is not on screen"
    assert columns.max() < 16 and rows.min() > 100, "it should be next to player 3's side of the court"
