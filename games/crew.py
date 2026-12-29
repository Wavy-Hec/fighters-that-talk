"""Doom with two players in every fighter. The lookout sees and walks. The gunner turns and shoots, but sees nothing. In
doom-crew-talk, the lookout says one of 7 words with every step, or stays quiet, and the gunner sees which one."""
import cv2
import numpy as np

from .arena import WHITE
from .common import SIGHTS, WORDS
from .doom import CHOICES
from .doom_match import BLUE, RED, DoomMatches

# Smaller than the arena for four fighters, because two would hardly ever meet there.
ARENA = """
##########
#S......S#
#........#
#..#..#..#
#..#..#..#
#........#
#S......S#
##########
"""


def write_centred(picture, text, y, size, thickness):
    (width, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, thickness)
    place = picture.shape[1] // 2 - width // 2, y
    cv2.putText(picture, text, place, cv2.FONT_HERSHEY_SIMPLEX, size, WHITE, thickness, cv2.LINE_AA)


class CrewDoom(DoomMatches):
    """Players 0 and 1 are the lookouts of the red and the blue fighter, and 2 and 3 their gunners."""

    # For words.py: what a gunner can press after a word, as a row of CONTROLS and the choice in it.
    reactions = {"turns left": (2, 1), "turns right": (2, 2), "shoots": (3, 1)}

    best_words = ()  # the agent's own words for each of the SIGHTS, to show people what they mean

    def __init__(self, matches, talk=False, **options):
        super().__init__(matches, 2, ARENA, CHOICES + ([WORDS] if talk else []), **options)
        self.talk = talk
        players = np.arange(self.num_envs).reshape(-1, 4)  # a row for every match
        self.lookouts, self.gunners = players[:, :2].reshape(-1), players[:, 2:].reshape(-1)

    def listens(self, player):
        return player in self.gunners

    def _press_buttons(self):
        for f, (lookout, gunner) in enumerate(zip(self.actions[self.lookouts], self.actions[self.gunners])):
            self._press(f, [*lookout[:2], *gunner[2:4]])  # the first two rows are for walking
        if self.talk:
            self.words = self.actions[:, -1].copy()

    def _look(self):
        self._read()
        pictures = np.zeros((self.num_envs, 84, 84, 1), np.uint8)
        pictures[self.lookouts] = [self._view(f) for f in self.fighters]
        for gunner in self.gunners:
            if word := self.heard_by(gunner):
                pictures[gunner, :, 12 * word - 12 : 12 * word] = 255  # each word is a white bar at its own place
        return pictures

    def sights(self):
        """Where every lookout sees a rival, as a number from SIGHTS. It is -1 for gunners, who have nothing to say."""
        sights = np.full(self.num_envs, -1)
        sights[self.lookouts] = [self._sight(f) for f in self.fighters]
        return sights

    def get_images(self):
        """For films: a map of every match, then what both lookouts see, and then their words and what they mean."""
        words, images = self.words[self.lookouts], []
        for match, pair in enumerate(np.reshape(self.fighters, (-1, 2))):
            views = [self.states[f].screen_buffer.copy() for f in pair]
            strips = [np.zeros((60, 160, 3), np.uint8) for _ in pair]
            for f, view, strip in zip(pair, views, strips):
                view[:4] = BLUE if f % 2 else RED
                if words[f]:
                    write_centred(strip, str(words[f]), 34, size=1.1, thickness=3)
                    if words[f] in self.best_words:
                        write_centred(strip, SIGHTS[self.best_words.index(words[f])], 54, size=0.45, thickness=1)
            images.append(np.vstack([self._map(match), np.hstack(views), np.hstack(strips)]))
        return images
