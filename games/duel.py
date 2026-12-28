"""Boxing and Pong for two. In training, one agent plays both players and learns by playing itself. In play.py, a person
takes the place of the second one."""
from types import SimpleNamespace

import ale_py
import numpy as np

from .atari import for_several
from .common import TeamGame, shrink

DUELS = {
    "boxing-1v1": SimpleNamespace(
        file="boxing.bin",
        mode=2,  # Atari's number for the version with two players
        buttons=range(18),  # every direction of the joystick, with and without a punch, by Atari's numbers
        mirrored=(0, 1, 2, 4, 3, 5, 7, 6, 9, 8, 10, 12, 11, 13, 15, 14, 17, 16),  # the same with left and right swapped
        colours=((214, 214, 214), (0, 0, 0)),  # of the first and the second player
    ),
    "pong-1v1": SimpleNamespace(
        file="pong.bin",
        mode=3,
        # Stay, up and down, all with the fire button. Somebody has to serve, and it also makes every hit harder.
        buttons=(1, 11, 12),
        mirrored=(1, 11, 12),
        colours=((92, 186, 92), (213, 130, 74)),
    ),
}


def person_button(game, down):
    """Atari's number for what a person holds. The buttons have the same names as in 2v2 Doom."""
    up = ("MOVE_FORWARD" in down) - ("MOVE_BACKWARD" in down)
    right = bool({"MOVE_RIGHT", "TURN_RIGHT"} & down) - bool({"MOVE_LEFT", "TURN_LEFT"} & down)
    if game == "pong-1v1":
        return DUELS[game].buttons[up]  # stay, up, or the last one
    name = ("", "UP", "DOWN")[up] + ("", "RIGHT", "LEFT")[right] + ("FIRE" if "ATTACK" in down else "")
    return ale_py.Action[name or "NOOP"].value  # UPRIGHTFIRE is 14, for example


class Duel:
    """One round of Boxing, or a game of Pong up to 21. The first player is the white boxer, or the paddle on the
    right. The second one sees everything mirrored and in swapped colours. So every agent sees itself as the first."""

    def __init__(self, game):
        self.rules = DUELS[game]
        self.game = for_several(self.rules.file, self.rules.mode)
        self.reset()

    def reset(self):
        self.game.reset_game()
        self.lead, self.over = 0, False  # by how many points the first player leads
        self.screen = self.before = self.game.getScreenRGB()

    def frame(self, first, second):
        """Play one of Atari's 60 frames per second. Returns the points of the first player."""
        points = int(self.game.act([first, second])[0])
        self.lead += points
        self.over = self.game.game_over()
        self.before, self.screen = self.screen, self.game.getScreenRGB()
        return points

    def picture(self, player):
        """What an agent sees: the last two frames laid over each other, small and grey."""
        frames = self.before, self.screen
        if player == 1:
            frames = [self._other_side(frame) for frame in frames]
        return shrink(np.maximum(*frames))

    def _other_side(self, frame):
        other = frame[:, ::-1].copy()
        first, second = ((other == colour).all(axis=2) for colour in self.rules.colours)
        other[first], other[second] = self.rules.colours[::-1]
        other[:, :8], other[:, -8:] = frame[:, :8], frame[:, -8:]  # Boxing has a black edge on the left, for both
        return other


class Duels(TeamGame):
    """Matches of one against one for training."""

    def __init__(self, matches, game):
        super().__init__(matches, [len(DUELS[game].buttons)], players=2)
        self.matches = [Duel(game) for _ in range(matches)]
        self.boxing = game == "boxing-1v1"

    def reset(self):
        for match in self.matches:
            match.reset()
        return np.stack([match.picture(player) for match in self.matches for player in (0, 1)])

    def step_wait(self):
        made, over = np.zeros((len(self.matches), 2), np.float32), np.zeros((len(self.matches), 2), bool)
        pictures, infos = [], [{} for _ in range(self.num_envs)]
        for m, (match, (first, second)) in enumerate(zip(self.matches, self.actions.reshape(-1, 2))):
            for _ in range(4):  # hold each button for 4 frames, like the solo Atari games
                earned = match.frame(match.rules.buttons[first], match.rules.mirrored[second])
                made[m] += max(earned, 0), max(-earned, 0)
            if match.over:
                over[m] = True
                for player in (0, 1):
                    infos[2 * m + player]["terminal_observation"] = match.picture(player)
                match.reset()
            pictures += [match.picture(0), match.picture(1)]
        points = made - made[:, ::-1]
        # Boxers learn only from the punches they land. If the ones they take counted too, they would stay away.
        self.own_points = (made if self.boxing else points).reshape(-1)
        return np.stack(pictures), points.reshape(-1), over.reshape(-1), infos

    def get_images(self):
        return [match.screen for match in self.matches]
