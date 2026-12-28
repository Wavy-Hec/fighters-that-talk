"""Some 2v2 matches are played against an older version of the agent."""
import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecFrameStack

from games.past_selves import KEEP, PastSelves, remember
from games.team_pong import TeamPong

STAY, UP, DOWN = 0, 1, 2


class AlwaysGoesDown:
    def predict(self, pictures):
        return np.full((len(pictures), 1), DOWN), None


@pytest.fixture
def games(tmp_path):
    games = PastSelves(TeamPong(matches=8), tmp_path)
    games.reset()
    return games


def test_one_match_in_four(games):
    # 8 matches have 32 players. In 2 of them an older version plays 2 of the 4.
    assert games.num_envs == 32 - 2 * 2
    games.old = AlwaysGoesDown()
    games.step(np.full((28, 1), UP))
    pressed = games.venv.actions.reshape(8, 4)
    assert (pressed[:6] == UP).all()
    for match in pressed[6:]:
        red, blue = match[[0, 2]].tolist(), match[[1, 3]].tolist()
        assert sorted([red, blue]) == [[UP, UP], [DOWN, DOWN]]


def test_trainer_only_gets_its_own_players(games, monkeypatch):
    who = np.arange(32)  # everything carries its player's number
    monkeypatch.setattr(games.venv, "step_wait", lambda: (who, who, who, [{"player": p} for p in who]))
    pictures, points, over, infos = games.step_wait()
    noted = [info["player"] for info in infos]
    assert pictures.tolist() == points.tolist() == over.tolist() == noted == games.ours.tolist()


def test_points_against_an_older_version(games):
    games.old = AlwaysGoesDown()
    scored = 0
    for _ in range(600):
        _, points, _, _ = games.step(np.random.default_rng(0).integers(0, 3, (28, 1)))
        # Six full matches cancel out. What is left are the points against the older version.
        assert points[:24].sum() == 0
        assert points[24] == points[25] and points[26] == points[27]
        scored += abs(points[24:]).sum()
    assert scored > 0


def test_only_scores_against_an_older_version_count(games, monkeypatch):
    who = np.arange(32)
    monkeypatch.setattr(games.venv, "step_wait", lambda: (who, who, who, [{"episode": {"r": p}} for p in who]))
    _, _, _, infos = games.step_wait()
    # The first 6 matches are the agent against itself. Those always come out at 0 on average.
    counted = [info["episode"]["r"] for info in infos if "episode" in info]
    assert counted == games.ours[24:].tolist() and len(counted) == 4


def test_players_learn_from_their_own_points(tmp_path):
    pong = TeamPong(matches=4)
    pong.own_points = np.arange(16)  # like in 2v2 Doom
    games = PastSelves(VecFrameStack(pong, 4), tmp_path)
    games.reset()
    _, points, _, _ = games.step(np.full((14, 1), STAY))
    assert points.tolist() == games.ours.tolist(), "the last match has an older version in it"


def test_new_rival_after_a_match(tmp_path):
    games = PastSelves(VecFrameStack(TeamPong(matches=4, talk=True), 4), tmp_path)
    games.reset()
    remember(PPO("CnnPolicy", games, n_steps=8, batch_size=8).policy, 50_000, tmp_path)
    for _ in range(3000):
        _, _, over, _ = games.step(np.stack([games.action_space.sample() for _ in range(games.num_envs)]))
        if over[-2:].any():  # the last match is the one with an older version in it
            break
    assert games.old is not None
    games.step(np.zeros((14, 2), int))


def test_random_rivals_at_first(games):
    assert games.old is None
    pressed = set()
    for _ in range(30):
        games.step(np.full((28, 1), STAY))
        pressed |= set(games.venv.actions[24:].reshape(-1).tolist())
    assert pressed == {STAY, UP, DOWN}


def test_stopping_mid_save(tmp_path):
    class StoppedHalfway:
        def save(self, path):
            path.write_bytes(b"half")
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        remember(StoppedHalfway(), 50_000, tmp_path)
    games = PastSelves(TeamPong(matches=4), tmp_path)
    games.reset()
    assert games.old is None


def test_only_the_newest_are_kept(tmp_path):
    class Policy:
        def save(self, path):
            path.write_text("saved")

    for steps in range(50_000, 50_000 * (KEEP + 4), 50_000):
        remember(Policy(), steps, tmp_path)
    kept = sorted(int(file.stem) for file in tmp_path.iterdir())
    assert len(kept) == KEEP and kept[-1] == 50_000 * (KEEP + 3) and kept[0] == 50_000 * 4
