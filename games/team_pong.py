"""2v2 Pong. One agent plays all four players, and learns by playing itself.

One player of each team only sees the top half of the court and the other only the bottom half, plus their own team's
paddles. With talk=True they can also say one of 7 words with every step, or stay quiet. Only their teammate hears it,
so talking is the only way to know what is happening on the other half.
"""
from pathlib import Path

import ale_py
import cv2
import multi_agent_ale_py
import numpy as np

from .common import WORDS, TeamGame, draw_word, shrink

multi_agent_ale_py.ALEInterface.setLoggerMode("error")
PONG = str(Path(ale_py.__file__).parent / "roms" / "pong.bin")
FOUR_PLAYERS = 6  # Pong's built-in 2v2 mode
# Stay, up and down. These are Atari's numbers for fire, right + fire and left + fire. Fire is the serve button. It is
# always held, because someone has to serve, and the game takes a point from a team that waits more than 2 seconds.
BUTTONS = (1, 11, 12)
COURT = slice(34, 194)  # the rows of the screen between the two walls
WORD_ROWS = 14  # the scoreboard rows at the top of the picture, reused to show the word
MIDDLE = 46  # the row halfway down the court
OWN_TEAM = 73  # the column where a player's own team stands


class TeamPong(TeamGame):
    """Players 0 and 2 are the right team, 1 and 3 the left team."""

    def __init__(self, matches, talk=False):
        super().__init__(matches, [len(BUTTONS), WORDS] if talk else [len(BUTTONS)])
        self.talk = talk
        self.matches = [self._start() for _ in range(matches)]
        self.words = np.zeros((matches, 4), int)  # what every player said last

    @staticmethod
    def _start():
        match = multi_agent_ale_py.ALEInterface()
        match.setFloat("repeat_action_probability", 0.0)
        match.loadROM(PONG)
        match.setMode(FOUR_PLAYERS)
        match.reset_game()
        return match

    def _pictures(self, m):
        """What each of the four players in match m sees."""
        court = shrink(self.matches[m].getScreenRGB())
        views = []
        for player in range(4):
            # Flip the left team's view, so everybody sees their own team on the right.
            view = court[:, ::-1].copy() if player in (1, 3) else court.copy()
            view[:WORD_ROWS] = 0
            second = player >= 2
            if second:
                view[10:WORD_ROWS] = 255  # a white bar marks the second player of each team
            hidden = slice(WORD_ROWS, MIDDLE) if second else slice(MIDDLE, 84)
            view[hidden, :OWN_TEAM] = 0
            draw_word(view, self.words[m, (player + 2) % 4])  # what the teammate just said
            views.append(view)
        return views

    def sights(self):
        """Where every player sees the ball, as a number from SIGHTS: in their own half, or next to their own team."""
        sights = np.zeros((len(self.matches), 4), int)
        for m, match in enumerate(self.matches):
            white = (match.getScreenRGB()[COURT] == 236).all(axis=2)  # nothing but the ball
            rows, columns = np.nonzero(white)
            for player in range(4 if len(rows) else 0):
                across = columns.mean() / 160
                if player in (1, 3):
                    across = 1 - across  # the left team sees it mirrored
                if (player < 2) == (rows.mean() < 80) or across >= OWN_TEAM / 84:
                    sights[m, player] = 1 + int(3 * across)
        return sights.reshape(-1)

    def reset(self):
        for match in self.matches:
            match.reset_game()
        self.words[:] = 0
        return np.stack([view for m in range(len(self.matches)) for view in self._pictures(m)])

    def step_wait(self):
        pictures, points = [], np.zeros((len(self.matches), 4), np.float32)
        over = np.zeros((len(self.matches), 4), bool)
        infos = [{} for _ in range(self.num_envs)]
        choices = self.actions.reshape(len(self.matches), 4, -1)
        for m, match in enumerate(self.matches):
            buttons = [BUTTONS[choice] for choice in choices[m, :, 0]]
            for _ in range(4):  # hold each button for 4 frames, like the solo Atari games
                points[m] += match.act(buttons)
            if self.talk:
                self.words[m] = choices[m, :, 1]
            if match.game_over():
                over[m] = True
                for player, view in enumerate(self._pictures(m)):
                    infos[m * 4 + player]["terminal_observation"] = view
                match.reset_game()
                self.words[m] = 0
            pictures += self._pictures(m)
        return np.stack(pictures), points.reshape(-1), over.reshape(-1), infos

    def get_images(self):
        """The screens for people watching, with each player's word written beside their half."""
        screens = [match.getScreenRGB() for match in self.matches]
        for screen, words in zip(screens, self.words):
            for player, word in enumerate(words):
                if word:
                    spot = (3 if player in (1, 3) else 147, 75 if player < 2 else 160)
                    cv2.putText(screen, str(word), spot, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255))
        return screens

    def close(self):
        pass
