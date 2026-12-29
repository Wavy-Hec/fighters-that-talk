"""2v2 Doom, where every player has a fighter of their own. In doom-2v2-ping, players can also ping the rival they see:
a white block at the edge of their teammate's view shows on which side that rival is."""
import cv2
import numpy as np

from .arena import ARENA, WHITE, YELLOW
from .common import teammate_of
from .doom import CHOICES
from .doom_match import BLUE, RED, DoomMatches, turn_to

PING_LASTS = 26  # steps, which is 3 seconds


class TeamDoom(DoomMatches):
    """Every player is also a fighter, with the same number."""

    hide_pings = False  # the lessons change this while a team trains

    def __init__(self, matches, ping=False, **options):
        super().__init__(matches, 4, ARENA, CHOICES + ([2] if ping else []), **options)
        self.ping = ping

    def reset(self):
        self.pings = [None] * self.num_envs  # the last ping every player got: which rival, where, and until which step
        return super().reset()

    def _press_buttons(self):
        for p, choices in enumerate(self.actions):
            self._press(p, choices)
        if self.ping:
            self.words = self.actions[:, -1].copy()  # 1 is a ping

    def _look(self):
        self._read()
        self._ping()
        return np.stack([self._picture(p) for p in self.fighters])

    def sights(self):
        """Where every player sees a rival, as a number from SIGHTS."""
        return np.array([self._sight(p) for p in self.fighters])

    def _pinged(self, p):
        """The rival that player p pings, or None. If they see two, it is the one closest to where they aim."""
        if not (self.ping and self.words[p]):
            return None
        middle = self.states[p].screen_buffer.shape[1] / 2  # a person has a larger screen than agents
        rivals = [(abs(label.x + label.width / 2 - middle), other) for other, label in self._rivals_in_view(p)]
        return min(rivals)[1] if rivals else None

    def _ping(self):
        """Update the last ping that every player got. It keeps its place, even if the rival walks on."""
        for p in self.fighters:
            rival = self._pinged(teammate_of(p))
            if rival is not None:
                self.pings[p] = rival, self.facts[rival, 3:5].copy(), self.steps + PING_LASTS
            elif self.pings[p]:
                rival, _, end = self.pings[p]
                if self.steps >= end or self.facts[rival, 2] <= 0:
                    self.pings[p] = None

    def _ping_side(self, p):
        """On which side player p sees the ping they got. None if they see a rival themselves or already look there."""
        if self.hide_pings or not self.pings[p] or self._rivals_in_view(p):
            return None
        turn = turn_to(self.facts[p], self.pings[p][1])
        return "left" if turn > 25 else "right" if turn < -25 else None

    def _to_teammate(self, p):
        """How far player p would have to turn to look at their teammate, or None if the teammate is dead."""
        teammate = self.facts[teammate_of(p)]
        return turn_to(self.facts[p], teammate[3:5]) if teammate[2] > 0 else None

    def _picture(self, p):
        picture = self._view(p)
        picture[:12] = 0  # the strip with the marker for the teammate, where the middle is straight ahead
        if (turn := self._to_teammate(p)) is not None:
            middle = 42 - round(turn / 180 * 38)
            picture[8:12, middle - 2 : middle + 2] = 255
        if side := self._ping_side(p):
            edge = 8 if side == "left" else 70
            picture[40:49, edge : edge + 6] = 255  # as white as a rival, because players turn to those anyway
        return picture

    def get_images(self):
        """For films: a map of every match, then the red team's views on the left and the blue team's on the right."""
        images = []
        for first in range(0, self.num_envs, 4):
            views, arrows = [], []
            for p in range(first, first + 4):
                view = self.states[p].screen_buffer.copy()
                view[:4] = BLUE if p % 2 else RED
                if (turn := self._to_teammate(p)) is not None:
                    middle = 80 - round(turn / 180 * 74)
                    view[5:8, middle - 5 : middle + 5] = WHITE
                if side := self._ping_side(p):
                    edge = 15 if side == "left" else 133
                    view[57:70, edge : edge + 12] = YELLOW  # agents see it in white
                if (rival := self._pinged(p)) is not None:
                    cv2.putText(view, "ping", (5, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2)
                    if self.facts[p, 2] > 0:
                        arrows.append((self.facts[p, 3:5], self.facts[rival, 3:5]))
                views.append(view)
            images.append(np.vstack([self._map(first // 4, arrows), np.hstack(views[:2]), np.hstack(views[2:])]))
        return images
