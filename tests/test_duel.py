"""The 1v1 games: an agent against itself in training, and against a person in play.py."""
import ale_py
import cv2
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
    before = game.matches[0].screen
    for _ in range(15):
        pictures, *_ = game.step(np.array([[first], [second]]))
    return before, game.matches[0].screen, pictures


def test_both_players_see_themselves_as_the_white_boxer_on_the_left():
    _, screen, pictures = box(NOTHING, NOTHING)
    (white_down, white_right), (black_down, black_right) = place(screen, WHITE), place(screen, BLACK)
    assert white_right < 45 < black_right
    seen = Duel("boxing-1v1")._view(screen, 1)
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
    first, made, over = duels.reset(), 0, np.zeros(4, bool)
    while not over.any():
        pictures, points, over, infos = duels.step(dice.integers(len(DUELS[game].buttons), size=(4, 1)))
        made += abs(points).sum()
        assert points[0] == -points[1] and points[2] == -points[3]
    assert made
    assert over[0] == over[1] and over[2] == over[3]
    ended = over.argmax()
    assert (pictures[ended] == first[ended]).all(), "the next match starts from the beginning"
    assert (infos[ended]["terminal_observation"] != first[ended]).any(), "this is the end of the last one"


def mirror(button):
    """The same button with left and right swapped, by its name."""
    name = ale_py.Action(button).name
    return ale_py.Action[name.replace("LEFT", "?").replace("RIGHT", "LEFT").replace("?", "RIGHT")].value


def test_mirrored_buttons():
    for game, rules in DUELS.items():
        if game == "pong-1v1":  # there, left and right on the joystick mean down and up
            assert rules.mirrored == rules.buttons
        else:
            assert [mirror(button) for button in rules.buttons] == list(rules.mirrored)


AHEAD, NORTH, EAST, WEST, SOUTH = range(5)  # the buttons in Surround


def heads(match, player):
    """Where this player sees both heads: their own, which is white, and the rival's."""
    view = match._view(match.screen, player)[40:190]
    return [np.argwhere((view == colour).all(axis=2)).mean(axis=0) for colour in ((255, 255, 255), (200, 200, 200))]


@pytest.mark.parametrize("player", [0, 1])
def test_everybody_steers_the_white_snake_on_the_right(player):
    duels = Duels(matches=1, game="surround-1v1")
    duels.reset()
    match = duels.matches[0]
    mine, theirs = heads(match, player)
    assert mine[1] > 100 and theirs[1] < 60
    for way, down, right in ((SOUTH, 9, 0), (SOUTH, 9, 0), (EAST, 0, 4), (NORTH, -9, 0), (EAST, 0, 4), (WEST, 0, 4)):
        choices = np.full((2, 1), AHEAD)
        choices[player] = way
        duels.step(choices)
        before, (mine, _) = mine, heads(match, player)
        assert (mine - before).tolist() == [down, right], "one step is one move, and nobody can turn straight back"
    assert (heads(match, player)[1] - theirs).tolist() == [0, 6 * 4], "the rival went straight on, to the right"


def test_in_surround_the_own_head_is_always_in_the_middle():
    duels = Duels(matches=1, game="surround-1v1")
    pictures, match = duels.reset(), duels.matches[0]
    for way in (SOUTH, SOUTH, EAST, NORTH, NORTH):
        for player, picture in enumerate(pictures[:, :80, :80, 0]):
            places = picture[::2].copy()  # each place is 2 by 1 pixels
            assert (picture == places.repeat(2, axis=0)).all()
            assert np.argwhere(places == 255).tolist() == [[20, 40]]
            field = cv2.cvtColor(match._view(match.screen, player), cv2.COLOR_RGB2GRAY)[30::9, 1::4]
            (row, column), = np.argwhere(field == 255)
            around = places[20 - row : 40 - row, 40 - column : 80 - column]
            assert (around == field).all() and (field[[0, -1]] == 147).all() and (field[:, [0, -1]] == 147).all()
            around[:] = 147
            assert (places == 147).all(), "everything outside looks like a wall"
        pictures, *_ = duels.step(np.array([[way], [way]]))


def test_when_two_snakes_meet_both_still_see_what_is_around_them():
    duels = Duels(matches=1, game="surround-1v1")
    duels.reset()
    for way in [NORTH] * 5 + [WEST] * 10:  # they go up and then towards each other, and only crash with the next move
        pictures, points, *_ = duels.step(np.array([[way], [way]]))
        assert not points.any()
    for places in pictures[:, :80:2, :80, 0]:
        assert places[20, 40] == places.max(), "one head covers the other one"
        assert (places[:16] == 147).all() and places[16, 40] == 69, "the wall at the top is five places away"


def test_a_step_is_one_move_even_when_the_snakes_get_faster():
    duels = Duels(matches=1, game="surround-1v1")
    duels.reset()
    match, frame, frames = duels.matches[0], duels.matches[0].frame, 0

    def counting(first, second):
        nonlocal frames
        frames += 1
        return frame(first, second)

    match.frame = counting
    lengths = []
    for move in range(60):  # both go up and down in lanes next to each other
        before, _ = heads(match, 0)
        lane = move % 8
        way = WEST if lane == 7 else NORTH if move // 8 % 2 else SOUTH
        frames = 0
        _, points, _, _ = duels.step(np.array([[way], [way]]))
        assert not points.any(), "somebody crashed"
        assert abs(heads(match, 0)[0] - before).sum() in (4, 9)
        lengths.append(frames)
    assert lengths[5] >= 15 and lengths[-1] <= 9


def test_who_crashes_loses_the_point():
    duels = Duels(matches=1, game="surround-1v1")
    duels.reset()
    total = np.zeros(2)
    for _ in range(12):
        _, points, _, _ = duels.step(np.array([[NORTH], [AHEAD]]))  # the first player runs into the wall at the top
        assert (duels.own_points == points).all(), "they learn from both, because staying alive is all that counts"
        total += points
    assert total.tolist() == [-1, 1]


def test_a_head_on_crash_gives_nobody_a_lead():
    duels = Duels(matches=1, game="surround-1v1")
    duels.reset()
    steps, over = 0, [False]
    while not over[0]:
        _, points, over, _ = duels.step(np.array([[AHEAD], [AHEAD]]))
        assert not points.any()
        steps += 1
    assert steps < 1000, "both get a point each time, so it is over after ten rounds"


def test_boxers_learn_only_from_the_punches_they_land():
    duels = Duels(matches=1, game="boxing-1v1")
    duels.reset()
    duels.matches[0].frame = lambda first, second: next(landed)
    landed = iter([2, 0, -1, 0])  # the first one lands a good punch, and then the second one a weak one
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
        return person_button("boxing-1v1", down)

    def pong(*down):
        return person_button("pong-1v1", down)

    def surround(*down):
        return person_button("surround-1v1", down)

    assert (boxing(), boxing("MOVE_FORWARD"), boxing("TURN_LEFT")) == (NOTHING, UP, LEFT)
    assert boxing("MOVE_FORWARD", "TURN_RIGHT", "ATTACK") == 14  # up, right and punch
    assert boxing("MOVE_FORWARD", "MOVE_BACKWARD") == NOTHING, "that cancels out"
    assert (pong(), pong("MOVE_FORWARD"), pong("MOVE_BACKWARD")) == (1, 11, 12)
    # A snake that goes diagonally could slip through a trail, and agents have no button for it.
    assert (surround(), surround("MOVE_FORWARD"), surround("TURN_LEFT")) == (NOTHING, UP, LEFT)
    assert surround("MOVE_FORWARD", "TURN_RIGHT") == RIGHT, "the last one counts"
    assert surround("TURN_RIGHT", "MOVE_FORWARD") == UP
