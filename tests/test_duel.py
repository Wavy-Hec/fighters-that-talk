"""Boxing and Pong for two: an agent against itself in training, and against a person in play.py."""
import numpy as np
import pytest

from games.duel import DUELS, Duel, Duels, person_button

NOTHING, PUNCH, UP, RIGHT, LEFT, DOWN = range(6)
WHITE, BLACK = (214, 214, 214), (0, 0, 0)
RING = slice(40, 175), slice(35, 125)


def place(screen, colour):
    """The middle of everything in this colour inside the ring: how far down, and how far to the right."""
    return np.argwhere((screen[RING] == colour).all(axis=2)).mean(axis=0)


def box(first, second):
    game = Duels(matches=1, game="boxing-1v1")
    game.reset()
    for _ in range(15):  # the boxers cannot move in the first second
        game.step(np.array([[NOTHING], [NOTHING]]))
    before = game.matches[0].screen
    for _ in range(15):
        pictures, *_ = game.step(np.array([[first], [second]]))
    return before, game.matches[0].screen, pictures


def test_both_players_see_themselves_as_the_white_boxer_on_the_left():
    _, screen, pictures = box(NOTHING, NOTHING)
    (white_down, white_right), (black_down, black_right) = place(screen, WHITE), place(screen, BLACK)
    assert white_right < 45 < black_right
    seen = Duel("boxing-1v1")._other_side(screen)
    assert place(seen, WHITE) == pytest.approx([black_down, 89 - black_right], abs=1)
    assert place(seen, BLACK) == pytest.approx([white_down, 89 - white_right], abs=1)
    assert pictures.shape == (2, 84, 84, 1) and (pictures[0] != pictures[1]).any()
    assert (seen[:, :8] == screen[:, :8]).all(), "the edge on the left is black for both, like a boxer"
    assert (seen[:, -8:] == screen[:, -8:]).all()


@pytest.mark.parametrize("button, down, right", [(RIGHT, 0, 1), (DOWN, 1, 0), (UP, -1, 0)])
def test_each_player_moves_their_own_boxer_in_their_own_view(button, down, right):
    before, after, _ = box(button, NOTHING)
    moved, still = place(after, WHITE) - place(before, WHITE), place(after, BLACK) - place(before, BLACK)
    if button != UP:  # the white boxer starts at the top
        assert np.dot(moved, (down, right)) > 5
    assert abs(still).max() < 2
    before, after, _ = box(NOTHING, button)
    moved = place(after, BLACK) - place(before, BLACK)
    if button != DOWN:  # and the black one at the bottom
        assert np.dot(moved, (down, -right)) > 5, "for the black boxer, right in their view is left on the screen"


@pytest.mark.parametrize("game", DUELS)
def test_points_and_the_end_of_a_match(game):
    duels, dice = Duels(matches=2, game=game), np.random.default_rng(0)
    first, lead, over = duels.reset(), np.zeros(4), np.zeros(4, bool)
    while not over.any():
        pictures, points, over, infos = duels.step(dice.integers(len(DUELS[game].buttons), size=(4, 1)))
        lead += points
        assert points[0] == -points[1] and points[2] == -points[3]
    assert lead.any()
    assert over[0] == over[1] and over[2] == over[3]
    ended = over.argmax()
    assert (pictures[ended] == first[ended]).all(), "the next match starts from the beginning"
    assert (infos[ended]["terminal_observation"] != first[ended]).any(), "this is the end of the last one"


def test_boxers_learn_only_from_the_punches_they_land():
    duels = Duels(matches=1, game="boxing-1v1")
    duels.reset()
    duels.matches[0].frame = lambda first, second: next(landed)
    landed = iter([2, 0, -1, 0])  # the first boxer lands a good punch, and then the second one a weak one
    _, points, _, _ = duels.step(np.array([[PUNCH], [PUNCH]]))
    assert points.tolist() == [1, -1]
    assert duels.own_points.tolist() == [2, 1]


def test_pong_players_also_learn_from_the_points_they_lose():
    duels = Duels(matches=1, game="pong-1v1")
    duels.reset()
    duels.matches[0].frame = lambda first, second: next(scored)
    scored = iter([0, -1, 0, 0])
    _, points, _, _ = duels.step(np.array([[0], [0]]))
    assert points.tolist() == duels.own_points.tolist() == [-1, 1]


@pytest.mark.parametrize("player", [0, 1])
def test_up_in_pong(player):
    duels = Duels(matches=1, game="pong-1v1")
    duels.reset()
    for _ in range(15):
        before, *_ = duels.step(np.zeros((2, 1), int))
    for _ in range(3):
        after, *_ = duels.step(np.array([[player == 0], [player == 1]], int))  # 1 is up
    change = (after[player].astype(int) - before[player])[14:, 70:]
    came, left = np.argwhere(change > 40)[:, 0], np.argwhere(change < -40)[:, 0]
    assert came.mean() < left.mean(), "everybody sees their own paddle on the right, and it goes up"


def test_buttons_of_a_person():
    def boxing(*down):
        return person_button("boxing-1v1", set(down))

    def pong(*down):
        return person_button("pong-1v1", set(down))

    assert (boxing(), boxing("MOVE_FORWARD"), boxing("TURN_LEFT")) == (NOTHING, UP, LEFT)
    assert boxing("MOVE_FORWARD", "TURN_RIGHT", "ATTACK") == 14  # up, right and punch
    assert boxing("MOVE_FORWARD", "MOVE_BACKWARD") == NOTHING, "that cancels out"
    assert (pong(), pong("MOVE_FORWARD"), pong("MOVE_BACKWARD")) == (1, 11, 12)
