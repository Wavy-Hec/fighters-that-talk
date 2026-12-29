"""The speaking lessons, which give words a meaning."""
import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecFrameStack

from games import speaking_lessons
from games.common import SIGHTS, WORDS, TeamGame
from games.past_selves import PastSelves
from games.speaking_lessons import PingLessons, SpeakingLessons
from listen import told

NOWHERE, LEFT, MIDDLE, RIGHT = range(len(SIGHTS))


class Looking(TeamGame):
    """Two rows of buttons and the words, in matches that never end. With every step, all players see something new:
    a white rival on the left, in the middle or on the right, or nobody. They get a point for turning to the rival."""

    def __init__(self, matches, words=WORDS, nobody=0.55):
        super().__init__(matches, choices=[3, 2, words])
        self.dice, self.nobody = np.random.default_rng(0), nobody  # how often they see no rival

    def _look(self):
        somebody = 1 - self.nobody
        self.seen = self.dice.choice(len(SIGHTS), self.num_envs, p=[self.nobody, *np.array([3, 4, 2]) / 9 * somebody])
        pictures = np.full((self.num_envs, 84, 84, 1), 90, np.uint8)
        for picture, sight in zip(pictures, self.seen):
            if sight != NOWHERE:
                picture[30:60, 28 * sight - 24 : 28 * sight - 8] = 255
        return pictures

    def sights(self):
        return self.seen

    def reset(self):
        return self._look()

    def step_wait(self):
        turned = self.actions[:, 0]  # not at all, to the left or to the right
        points = (turned == np.array([0, 1, 0, 2])[self.seen]).astype(np.float32)
        return self._look(), points, np.zeros(self.num_envs, bool), [{} for _ in range(self.num_envs)]

    def close(self):
        pass


def make_agent(folder, **options):
    games = PastSelves(VecFrameStack(Looking(matches=4, **options), 4), folder)
    return PPO("CnnPolicy", games, n_steps=32, n_epochs=1, ent_coef=0.01, seed=0, device="cpu")


@pytest.fixture
def agent(tmp_path):
    return make_agent(tmp_path)


def test_words_get_a_meaning(agent, monkeypatch):
    def how_much_they_tell():
        games, seen, said = VecFrameStack(Looking(matches=8), 4), [], []
        pictures = games.reset()
        for _ in range(50):
            seen.append(games.unwrapped.sights())
            choices = agent.predict(pictures)[0]
            said.append(choices[:, -1])
            pictures, *_ = games.step(choices)
        return told(np.concatenate(seen), np.concatenate(said))

    assert how_much_they_tell() < 0.05
    monkeypatch.setattr(agent, "train", lambda: None)  # so it learns nothing from points, only from the lessons
    agent.learn(12 * 32 * agent.n_envs, SpeakingLessons())
    assert how_much_they_tell() > 0.2


def test_lessons_only_change_the_words_and_points_everything_else(agent, monkeypatch):
    order, lesson, train = [], SpeakingLessons.lesson, agent.train

    def what_changes(teach):
        before = {name: value.clone() for name, value in agent.policy.state_dict().items()}
        teach()
        after = agent.policy.state_dict()
        weights, biases = (after[f"action_net.{part}"] != before[f"action_net.{part}"] for part in ("weight", "bias"))
        rows = (weights.any(dim=1) | biases).tolist()
        return {name for name in after if not torch.equal(after[name], before[name])}, rows[:5], rows[5:]

    def watched_lesson(self):
        changed, buttons, words = what_changes(lambda: lesson(self))
        assert changed == {"action_net.weight", "action_net.bias"} and not any(buttons) and all(words)
        order.append("lesson")

    def watched_training():
        changed, buttons, words = what_changes(train)
        assert len(changed) > 10 and all(buttons) and not any(words)
        order.append("training")

    monkeypatch.setattr(SpeakingLessons, "lesson", watched_lesson)
    monkeypatch.setattr(agent, "train", watched_training)
    lessons = SpeakingLessons()
    agent.learn(2 * 32 * agent.n_envs, lessons)
    agent.learn(1 * 32 * agent.n_envs, lessons)  # train.py calls this many times
    assert order == ["training", "lesson"] * 3


def test_points_do_not_depend_on_the_words(agent):
    agent.learn(32 * agent.n_envs, SpeakingLessons())
    pictures = agent.policy.obs_to_tensor(np.random.default_rng(0).integers(0, 255, (3, 84, 84, 4), np.uint8))[0]

    def how_likely(*choice):
        with torch.no_grad():
            return agent.policy.evaluate_actions(pictures, torch.tensor([choice] * 3))[1].tolist()

    assert how_likely(1, 0, 3) == how_likely(1, 0, 6) != how_likely(2, 0, 3)


def test_a_saved_agent_still_talks(agent, tmp_path):
    agent.learn(32 * agent.n_envs, SpeakingLessons())
    agent.save(tmp_path / "agent.zip")
    pictures = np.zeros((200, 84, 84, 4), np.uint8)
    choices = PPO.load(tmp_path / "agent.zip").predict(pictures)[0]
    assert choices.shape == (200, 3) and len(set(choices[:, -1])) > 1


def test_words_count_for_what_players_saw_when_they_said_them(agent, monkeypatch):
    noted, pictures, count = [], [], SpeakingLessons.count

    def watched_count(self, said, seen):
        noted.append((said, seen))
        count(self, said, seen)

    monkeypatch.setattr(SpeakingLessons, "count", watched_count)
    monkeypatch.setattr(SpeakingLessons, "lesson", lambda self: pictures.append(self.pictures))
    agent.learn(32 * agent.n_envs, SpeakingLessons())
    said, seen = map(np.array, zip(*noted))  # one row per step, one column per player
    newest = pictures[0][:, -1]  # the last of the four pictures
    shown = sum(sight * (newest[:, 45, 28 * sight - 16] == 255) for sight in (LEFT, MIDDLE, RIGHT))
    assert (seen.reshape(-1) == shown).all()
    assert (said.T.reshape(-1) == agent.rollout_buffer.actions[:, -1]).all()  # training sorts them by player


def test_a_word_can_change_its_meaning():
    lessons, seen = SpeakingLessons(), np.arange(32) % 4
    for meanings in ([5, 6, 7, 1], [6, 5, 7, 1]):  # words 5 and 6 swap
        for _ in range(3000):
            lessons.count(np.array(meanings)[seen], seen)
    tells = lessons.what_words_tell()
    assert min(tells[6, NOWHERE], tells[5, LEFT]) > 1.9 and max(tells[6, LEFT], tells[5, NOWHERE]) == -2


def test_words_that_nobody_says_for_a_very_long_time(monkeypatch):
    monkeypatch.setattr(speaking_lessons, "FADE", 0.5)  # so 1,500 steps are like 500,000
    lessons = SpeakingLessons()
    for _ in range(1500):
        lessons.count(np.zeros(4, int), np.arange(4))
    assert np.isfinite(lessons.what_words_tell()).all()


def test_players_learn_to_ping_when_they_see_a_rival(tmp_path, monkeypatch):
    rare = {"words": 2, "nobody": 0.8}  # so staying quiet is right most of the time, but no use to anybody
    agent, games = make_agent(tmp_path, **rare), VecFrameStack(Looking(matches=8, **rare), 4)

    def how_often_they_ping():
        seen, pinged, pictures = [], [], games.reset()
        for _ in range(50):
            seen.append(games.unwrapped.sights())
            choices = agent.predict(pictures)[0]
            pinged.append(choices[:, -1])
            pictures, *_ = games.step(choices)
        seen, pinged = np.concatenate(seen), np.concatenate(pinged)
        return [pinged[seen == sight].mean() for sight in (NOWHERE, LEFT, MIDDLE, RIGHT)]

    assert all(0.4 < share < 0.6 for share in how_often_they_ping())
    monkeypatch.setattr(agent, "train", lambda: None)  # so it learns nothing from points, only from the lessons
    agent.learn(8 * 32 * agent.n_envs, PingLessons())
    nowhere, *rival = how_often_they_ping()
    assert nowhere < 0.3 and min(rival) > 0.6
    assert agent.env.unwrapped.hide_pings, "players would learn that a ping is not a rival"
