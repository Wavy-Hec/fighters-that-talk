"""Some 2v2 matches are played against an older version of the agent."""
import numpy as np
import pytest

from games.past_selves import KEEP, PastSelves, remember
from games.team_pong import TeamPong

STAY, UP, DOWN = 0, 1, 2


class AlwaysGoesDown:
    def predict(self, pictures):
        return np.full(len(pictures), DOWN), None


@pytest.fixture
def practice(tmp_path):
    games = PastSelves(TeamPong(matches=8), tmp_path)
    games.reset()
    return games


def test_an_older_version_plays_one_team_in_a_quarter_of_the_matches(practice):
    # 8 matches have 32 players. In 2 of them an older version plays 2 of the 4.
    assert practice.num_envs == 32 - 2 * 2
    practice.old = AlwaysGoesDown()
    practice.step(np.full(28, UP))
    pressed = practice.venv.actions.reshape(8, 4)
    assert (pressed[:6] == UP).all()
    for match in pressed[6:]:
        red, blue = match[[0, 2]].tolist(), match[[1, 3]].tolist()
        assert sorted([red, blue]) == [[UP, UP], [DOWN, DOWN]]


def test_the_trainer_gets_the_pictures_and_points_of_its_own_players(practice):
    practice.old = AlwaysGoesDown()
    scored = 0
    for _ in range(600):
        pictures, points, over, infos = practice.step(np.random.default_rng(0).integers(0, 3, 28))
        assert pictures.shape == (28, 84, 84, 1) and len(points) == len(over) == len(infos) == 28
        # Six full matches cancel out. What is left are the points against the older version.
        assert points[:24].sum() == 0
        assert points[24] == points[25] and points[26] == points[27]
        scored += abs(points[24:]).sum()
    assert scored > 0


def test_before_there_is_an_older_version_the_rivals_press_random_buttons(practice):
    assert practice.old is None
    pressed = set()
    for _ in range(30):
        practice.step(np.full(28, STAY))
        pressed |= set(practice.venv.actions[24:].reshape(-1).tolist())
    assert pressed == {STAY, UP, DOWN}


def test_only_the_latest_older_versions_are_kept(tmp_path):
    class Policy:
        def save(self, path):
            path.write_text("a brain")

    for steps in range(50_000, 50_000 * (KEEP + 4), 50_000):
        remember(Policy(), steps, tmp_path)
    kept = sorted(int(file.stem) for file in tmp_path.iterdir())
    assert len(kept) == KEEP and kept[-1] == 50_000 * (KEEP + 3) and kept[0] == 50_000 * 4
