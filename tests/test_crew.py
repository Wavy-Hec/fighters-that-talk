"""Doom with two players in every fighter."""
from types import SimpleNamespace

import numpy as np
import pytest
from stable_baselines3 import PPO

from games import INCLUDED
from games.common import WORDS
from games.crew import ARENA, CrewDoom

NOTHING = [0, 0, 0, 0, 0]  # walk, step sideways, turn, shoot, word


@pytest.fixture
def match():
    games = []

    def start(**options):
        np.random.seed(0)  # so that the fighters start at the same places every time
        games.append(CrewDoom(matches=1, talk=True, **options))
        games[-1].reset()
        return games[-1]

    yield start
    for game in games:
        game.close()


class PretendCrews(CrewDoom):
    """Two matches without Doom, so fighters 0 to 3. Lookouts see a grey screen, and the rivals that `show` adds."""

    def __init__(self):
        self.num_envs, self.fighters_per_match, self.fighters, self.arena = 8, 2, range(4), ARENA
        self.words, self.misled = np.zeros(8, int), np.zeros(8, bool)
        self.lookouts, self.gunners = np.array([0, 1, 4, 5]), np.array([2, 3, 6, 7])
        self.facts = np.array([[0, 0, 100, 200 * f + 100, 300, 90, 0] for f in self.fighters], float)
        self.at_the_start, self.steps, self.length = self.facts, 0, 525
        self.states = [SimpleNamespace(
            screen_buffer=np.full((120, 160, 3), 90, np.uint8), labels_buffer=np.zeros((120, 160), np.uint8), labels=[],
        ) for _ in self.fighters]

    def _read(self):
        pass

    def show(self, viewer, rival, screen_x):
        x, y = self.facts[rival, 3:5]
        self.states[viewer].labels.append(SimpleNamespace(
            object_category="Player", object_position_x=x, object_position_y=y, value=1, x=screen_x, width=20))
        self.states[viewer].labels_buffer[40:80, screen_x : screen_x + 20] = 1


def test_who_presses_what(match):
    game = match()
    one, other = [1, 2, 1, 1, 3], [2, 1, 2, 0, 5]
    game.step(np.array([one, NOTHING, other, NOTHING]))
    # Forward, back, step left, step right, turn left, turn right, shoot.
    assert game.programs[0].get_last_action() == [1, 0, 0, 1, 0, 1, 0], "the lookout only walks"
    game.step(np.array([NOTHING, other, NOTHING, one]))
    assert game.programs[1].get_last_action() == [0, 1, 1, 0, 1, 0, 1], "the gunner only turns and shoots"
    assert not any(game.programs[0].get_last_action())


def test_lookouts_see_and_gunners_hear():
    crews = PretendCrews()
    crews.show(1, 0, screen_x=20)  # the blue lookout of the first match, player 1, sees the red fighter
    crews.words[:] = 0, 7, 5, 5, 1, 0, 5, 5  # what the gunners say, 5, does not matter
    pictures = crews._look()
    assert (pictures[1, 40:44, 14:18] == 255).all() and (pictures[[0, 4, 5]] == 90).all()
    bars = [np.flatnonzero(picture.all(axis=(0, 2))) for picture in pictures[[2, 3, 6, 7]]]
    assert [(bar[0], bar[-1]) if len(bar) else None for bar in bars] == [None, (72, 83), (0, 11), None]
    assert all(set(np.unique(picture)) <= {0, 255} for picture in pictures[[2, 3, 6, 7]]), "gunners see nothing else"


def test_silent_gunners_hear_nothing():
    crews = PretendCrews()
    crews.talk, crews.actions = False, np.ones((8, 4), int)
    crews._press = lambda f, choices: None
    crews._press_buttons()
    assert not crews._look()[crews.gunners].any()


def test_every_word_looks_different():
    crews, seen = PretendCrews(), set()
    for word in range(WORDS):
        crews.words[0] = word
        seen.add(crews._look()[2].tobytes())
    assert len(seen) == WORDS


def test_misled_gunners_hear_the_next_match():
    crews = PretendCrews()
    crews.words[[0, 1, 4, 5]] = 1, 2, 3, 4
    crews.misled[[1, 3, 4, 6]] = True  # the blue crew of the first match and the red one of the second
    assert [crews.heard_by(gunner) for gunner in crews.gunners] == [1, 4, 1, 4]


def test_where_lookouts_see_a_rival():
    crews = PretendCrews()
    crews.show(0, 1, screen_x=10)
    crews.show(1, 0, screen_x=70)
    crews.show(3, 2, screen_x=130)
    assert crews.sights().tolist() == [1, 2, -1, -1, 0, 3, -1, -1]


def test_a_pair_that_uses_words_hits(match):
    """The red lookout says where the rival is and walks until it sees one. Its gunner knows what the words mean."""
    game, lead, own = match(seconds=600), 0, np.zeros(4)
    for step in range(1500):
        sight, heard = game.sights()[0], game.heard_by(2)
        # 1 is the word for nobody, 2 for left, 3 for the middle and 4 for right.
        lookout = [1 if sight == 0 and step % 40 < 30 else 0, 0, 0, 0, sight + 1]
        gunner = [0, 0, {2: 1, 3: 0}.get(heard, 2), heard == 3, 0]
        _, points, _, _ = game.step(np.array([lookout, NOTHING, gunner, NOTHING]))
        assert points[0] == points[2] == -points[1] == -points[3]
        lead += points[0]
        own += game.own_points
        if lead > 1:
            break
    assert lead > 1, "it hardly hit anything"
    assert own[0] == own[2] > 0 == own[1] == own[3], "both players learn from what their fighter does"


def test_film_shows_the_words():
    crews = PretendCrews()
    quiet = crews.get_images()[1]
    crews.words[4], crews.words[7] = 6, 3  # the red lookout of the second match, and the blue gunner
    film = crews.get_images()
    assert film[1].shape == (256 + 120 + 60, 320, 3) and (film[0] == PretendCrews().get_images()[0]).all()
    changed = (film[1] != quiet).any(axis=2)
    assert not changed[:376].any(), "the word is only shown at the bottom"
    assert changed[376:, :160].any() and not changed[376:, 160:].any(), "only the red gunner hears it"


def test_film_shows_what_the_words_mean():
    crews = PretendCrews()
    for word, has_a_meaning in ((6, True), (5, False), (0, False)):
        crews.words[0], crews.best_words = word, ()
        before = crews.get_images()[0]
        crews.best_words = [0, 6, 7, 4]
        changed = (crews.get_images()[0] != before).any(axis=2)
        assert changed[376:, :160].any() == has_a_meaning and not changed[:376].any() and not changed[:, 160:].any()


def test_included_agent_knows_what_its_words_mean():
    quiet, *words = PPO.load(INCLUDED / "doom-crew-talk" / "agent.zip").best_words
    assert quiet == 0 and len({0, *words}) == 4
