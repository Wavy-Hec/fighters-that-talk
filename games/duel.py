"""The 1v1 games. In training, one agent plays both players. In play.py, a person is the second one."""
from dataclasses import dataclass

import ale_py
import cv2
import numpy as np

from .atari import make_multiplayer
from .common import TeamGame, shrink


def surround_picture(screen):
    """The player's own head is always in the middle, so the way ahead looks the same wherever they are."""
    places = cv2.cvtColor(screen, cv2.COLOR_RGB2GRAY)[30::9, 1::4]  # one pixel for each of the 20 x 40 places
    # Their head is the brightest place. When two heads meet, the rival's can cover it, but the place is the same.
    row, column = np.unravel_index(places.argmax(), places.shape)
    wide = np.full((40, 80), 147, np.uint8)  # everything outside looks like a wall
    wide[20 - row : 40 - row, 40 - column : 80 - column] = places
    picture = np.zeros((84, 84, 1), np.uint8)
    picture[:80, :80, 0] = wide.repeat(2, axis=0)
    return picture


@dataclass
class Rules:
    file: str
    mode: int  # Atari's number for this version of the game
    colours: tuple  # of the first and the second player
    buttons: tuple = tuple(range(18))  # by Atari's numbers: every direction of the joystick, with and without fire
    mirrored: tuple = (0, 1, 2, 4, 3, 5, 7, 6, 9, 8, 10, 12, 11, 13, 15, 14, 17, 16)  # with left and right swapped
    seen: tuple = None  # the colours in which agents see themselves and the rival, if not the real ones
    fight: bool = False  # players learn only from the hits they land themselves
    edge: int = 0  # columns on both sides of the screen that are not mirrored or recoloured
    frames: int = 4  # how long a step is, or in Surround the longest it can be
    grid: bool = False  # players move from place to place, and a step is one move


DUELS = {
    # The left edge of the screen is black, like the second boxer.
    "boxing-1v1": Rules("boxing.bin", 2, ((214, 214, 214), (0, 0, 0)), fight=True, edge=8),
    # Straight on, up, right, left and down. In grey, the real heads look almost like the trails. The snakes move after
    # every 15 frames at first, later after every 3, and only the last choice before a move counts.
    "surround-1v1": Rules("surround.bin", 6, ((223, 183, 85), (198, 108, 58)), (0, 2, 3, 4, 5), (0, 2, 4, 3, 5),
                          seen=((255, 255, 255), (200, 200, 200)), frames=16, grid=True),
    # Stay, up and down, always with the fire button, because somebody has to serve.
    "pong-1v1": Rules("pong.bin", 3, ((92, 186, 92), (213, 130, 74)), (1, 11, 12), (1, 11, 12)),
}


def person_button(game, down):
    """Atari's number for the buttons that a person holds down. They are named as in Doom, and the latest is last."""
    if game == "surround-1v1":
        down = down[-1:]  # two of them could be diagonal, and agents have no button for that
    down = {button.replace("TURN", "MOVE") for button in down}
    up = ("MOVE_FORWARD" in down) - ("MOVE_BACKWARD" in down)
    right = ("MOVE_RIGHT" in down) - ("MOVE_LEFT" in down)
    if game == "pong-1v1":
        return DUELS[game].buttons[up]  # -1 is the last one, down
    name = {1: "UP", 0: "", -1: "DOWN"}[up] + {1: "RIGHT", 0: "", -1: "LEFT"}[right]
    if "ATTACK" in down:
        name += "FIRE"
    return ale_py.Action[name or "NOOP"].value


class Duel:
    """One match. The second player sees it mirrored and in swapped colours, so every agent sees itself as the first."""

    def __init__(self, game):
        self.rules = DUELS[game]
        self.game = make_multiplayer(self.rules.file, self.rules.mode)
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

    def step(self):
        """Loop over this to play the frames of one step."""
        for _ in range(self.rules.frames):
            yield
            if self.rules.grid and (self.screen[1:] != self.before[1:]).any():  # the first row flickers
                return

    def picture(self, player):
        """What this player sees, small and grey."""
        if self.rules.grid:
            return surround_picture(self._view(self.screen, player))
        # The last two frames laid over each other, as in the solo games.
        return shrink(np.maximum(self._view(self.before, player), self._view(self.screen, player)))

    def _view(self, frame, player):
        view = frame.copy()
        inside = view[:, self.rules.edge : view.shape[1] - self.rules.edge]
        own, other = self.rules.colours[player], self.rules.colours[1 - player]
        mine = cv2.inRange(inside, own, own) > 0
        theirs = cv2.inRange(inside, other, other) > 0
        inside[mine], inside[theirs] = self.rules.seen or self.rules.colours
        if player == 1:
            inside[:] = inside[:, ::-1].copy()
        return view


class Duels(TeamGame):
    """Several matches at once, in which agents play both players."""

    def __init__(self, matches, game):
        super().__init__(matches, [len(DUELS[game].buttons)], players=2)
        self.matches = [Duel(game) for _ in range(matches)]
        self.fight = DUELS[game].fight

    def reset(self):
        for match in self.matches:
            match.reset()
        return np.stack([match.picture(player) for match in self.matches for player in (0, 1)])

    def step_wait(self):
        made = np.zeros((len(self.matches), 2), np.float32)
        over = np.zeros((len(self.matches), 2), bool)
        pictures, infos = [], [{} for _ in range(self.num_envs)]
        choices = self.actions.reshape(-1, 2)
        for m, match in enumerate(self.matches):
            first, second = choices[m]
            for _ in match.step():
                earned = match.frame(match.rules.buttons[first], match.rules.mirrored[second])
                made[m] += max(earned, 0), max(-earned, 0)
            if match.over:
                over[m] = True
                for player in (0, 1):
                    infos[2 * m + player]["terminal_observation"] = match.picture(player)
                match.reset()
            pictures += [match.picture(0), match.picture(1)]
        points = made - made[:, ::-1]
        # If the hits they take counted too, boxers would stay away from each other.
        self.own_points = (made if self.fight else points).reshape(-1)
        return np.stack(pictures), points.reshape(-1), over.reshape(-1), infos

    def get_images(self):
        return [match.screen for match in self.matches]
