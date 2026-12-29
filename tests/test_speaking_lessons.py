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
from words import told

NOWHERE, LEFT, MIDDLE, RIGHT = range(len(SIGHTS))


class PretendGame(TeamGame):
    """With every step, players see a white rival at a new place, or nobody. They get a point for turning to it."""

    def __init__(self, matches, words=WORDS, nobody=0.55):
        super().__init__(matches, choices=[3, 2, words])
        self.dice, self.nobody = np.random.default_rng(0), nobody  # how often they see no rival

    def _look(self):
        shares = np.array([3, 4, 2]) / 9 * (1 - self.nobody)  # of left, middle and right
        self.seen = self.dice.choice(len(SIGHTS), self.num_envs, p=[self.nobody, *shares])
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


def make_agent(folder, **options):
    games = PastSelves(VecFrameStack(PretendGame(matches=4, **options), 4), folder)
    return PPO("CnnPolicy", games, n_steps=32, n_epochs=1, ent_coef=0.01, seed=0, device="cpu")


@pytest.fixture
def agent(tmp_path):
    return make_agent(tmp_path)


def play(agent, **options):
    """What all players see and say in 50 steps."""
    games = VecFrameStack(PretendGame(matches=8, **options), 4)
    pictures, seen, said = games.reset(), [], []
    for _ in range(50):
        seen.append(games.unwrapped.sights())
        choices = agent.predict(pictures)[0]
        said.append(choices[:, -1])
        pictures, *_ = games.step(choices)
    return np.concatenate(seen), np.concatenate(said)


def test_words_get_a_meaning(agent, monkeypatch):
    assert told(*play(agent)) < 0.05
    monkeypatch.setattr(agent, "train", lambda: None)  # only the lessons teach it
    agent.learn(16 * 32 * agent.n_envs, SpeakingLessons())
    seen, said = play(agent)
    assert told(seen, said) > 0.6
    assert (said[seen == NOWHERE] == 0).mean() > 0.8 and (said[seen != NOWHERE] == 0).mean() < 0.3, "quiet means nobody"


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
    lessons = SpeakingLessons()
    agent.learn(32 * agent.n_envs, lessons)
    agent.save(tmp_path / "agent.zip")
    pictures, saved = np.zeros((200, 84, 84, 4), np.uint8), PPO.load(tmp_path / "agent.zip")
    choices = saved.predict(pictures)[0]
    assert choices.shape == (200, 3) and len(set(choices[:, -1])) > 1
    assert saved.best_words == lessons.best_words()


def test_a_word_counts_for_what_the_speaker_saw(agent, monkeypatch):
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
    for meanings in ([0, 6, 7, 1], [0, 7, 6, 1]):  # words 6 and 7 swap
        for _ in range(3000):
            lessons.count(np.array(meanings)[seen], seen)
        assert lessons.best_words() == meanings


def test_one_word_for_everything_splits():
    lessons, seen = SpeakingLessons(), np.random.default_rng(0).choice(len(SIGHTS), (3000, 32), p=[0.7, 0.1, 0.1, 0.1])
    for row in seen:
        lessons.count(np.full(32, 5), row)
    quiet, *words = lessons.best_words()
    assert quiet == 0 and 0 not in words and len(set(words)) == 3


def test_players_who_never_talk_do_not_count():
    lessons, same = SpeakingLessons(), SpeakingLessons()
    for _ in range(50):
        lessons.count(np.array([3, 4, 5, 6]), np.array([LEFT, -1, RIGHT, -1]))
        same.count(np.array([3, 5]), np.array([LEFT, RIGHT]))
    assert (lessons.counts == same.counts).all()


def test_players_who_never_talk_get_no_lessons(agent):
    lessons = SpeakingLessons()
    agent.learn(32 * agent.n_envs, lessons)
    lessons.sights = [np.array([LEFT, RIGHT, -1, -1]), None]  # the last one belongs to the next round
    lessons.pictures = np.zeros((4, 4, 84, 84), np.float32)
    lessons.pictures[2:] = np.nan  # learning from these would break the agent
    lessons.lesson()
    assert agent.policy.action_net.weight.isfinite().all()


def test_words_that_nobody_says_any_more(monkeypatch):
    monkeypatch.setattr(speaking_lessons, "FADE", 0.5)  # so 1,500 steps are like 500,000
    lessons = SpeakingLessons()
    for _ in range(1500):
        lessons.count(np.zeros(4, int), np.arange(4))
    assert len(set(lessons.best_words())) == 4 and (lessons.counts > 0).all()


def test_players_learn_to_ping_when_they_see_a_rival(tmp_path, monkeypatch):
    rare = {"words": 2, "nobody": 0.8}  # staying quiet is right most of the time
    agent = make_agent(tmp_path, **rare)

    def how_often_they_ping():
        seen, pinged = play(agent, **rare)
        return [pinged[seen == sight].mean() for sight in (NOWHERE, LEFT, MIDDLE, RIGHT)]

    assert all(0.4 < share < 0.6 for share in how_often_they_ping())
    monkeypatch.setattr(agent, "train", lambda: None)  # only the lessons teach it
    agent.learn(12 * 32 * agent.n_envs, PingLessons())
    nowhere, *rival = how_often_they_ping()
    assert nowhere < 0.3 and min(rival) > 0.6
    assert agent.env.unwrapped.hide_pings
