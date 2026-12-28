"""The 1v1 games: Boxing, Surround and Pong. In training, one agent plays both players and learns by playing itself. In
play.py, a person takes the place of the second one."""
from dataclasses import dataclass

import ale_py
import cv2
import numpy as np

from .atari import for_several
from .common import TeamGame, shrink


def around_me(screen):
    """The small picture for Surround. With its walls, the field has 20 rows of 40 places. Here each place is 2 by 1
    pixels, and the player's own head is always in the middle. So the way ahead looks the same wherever they are."""
    places = cv2.cvtColor(screen, cv2.COLOR_RGB2GRAY)[30::9, 1::4]
    # Their head is the brightest place. When two snakes meet, both heads share one, and the rival's can be on top.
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
    edge: int = 0  # this many columns on both sides of the screen stay as they are
    frames: int = 4  # how long a step is, or in Surround the longest it can be
    places: bool = False  # players move from place to place. A step is one move, and one careless move loses


DUELS = {
    # The left edge of the screen is black, like the second boxer.
    "boxing-1v1": Rules("boxing.bin", 2, ((214, 214, 214), (0, 0, 0)), fight=True, edge=8),
    # Straight on, up, right, left and down. In grey, the real heads look almost like the trails. At first, the snakes
    # move after every 15 frames, later after every 3. Only the last choice before a move counts, so a step is one move.
    "surround-1v1": Rules("surround.bin", 6, ((223, 183, 85), (198, 108, 58)), (0, 2, 3, 4, 5), (0, 2, 4, 3, 5),
                          seen=((255, 255, 255), (200, 200, 200)), frames=16, places=True),
    # Stay, up and down, all with the fire button. Somebody has to serve, and it also makes every hit harder.
    "pong-1v1": Rules("pong.bin", 3, ((92, 186, 92), (213, 130, 74)), (1, 11, 12), (1, 11, 12)),
}


def person_button(game, down):
    """Atari's number for the buttons that a person holds down, in the order in which they pressed them. They have the
    same names as in 2v2 Doom."""
    if game == "surround-1v1":
        down = down[-1:]  # two of them could be diagonal, and agents have no button for that
    up = ("MOVE_FORWARD" in down) - ("MOVE_BACKWARD" in down)
    right = bool({"MOVE_RIGHT", "TURN_RIGHT"} & set(down)) - bool({"MOVE_LEFT", "TURN_LEFT"} & set(down))
    if game == "pong-1v1":
        return DUELS[game].buttons[up]  # stay, up, or the last one
    name = ("", "UP", "DOWN")[up] + ("", "RIGHT", "LEFT")[right] + ("FIRE" if "ATTACK" in down else "")
    return ale_py.Action[name or "NOOP"].value  # UPRIGHTFIRE is 14, for example


class Duel:
    """One match. The second player sees everything mirrored and in swapped colours. So every agent sees itself as the
    first."""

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

    def step(self):
        """Loop over this to play the frames of one step, in which agents hold their buttons."""
        for _ in range(self.rules.frames):
            yield
            if self.rules.places and (self.screen[1:] != self.before[1:]).any():  # the first row flickers
                return

    def picture(self, player):
        """What an agent sees, small and grey: the last two frames laid over each other. In Surround, only the last."""
        if self.rules.places:
            return around_me(self._view(self.screen, player))
        return shrink(np.maximum(self._view(self.before, player), self._view(self.screen, player)))

    def _view(self, frame, player):
        """The screen in the colours that this player sees, and mirrored for the second one."""
        view = frame.copy()
        inside = view[:, self.rules.edge : view.shape[1] - self.rules.edge]
        colours = self.rules.colours
        mine, theirs = (cv2.inRange(inside, colours[p], colours[p]) > 0 for p in (player, 1 - player))
        inside[mine], inside[theirs] = self.rules.seen or self.rules.colours
        if player == 1:
            inside[:] = inside[:, ::-1].copy()
        return view


class Duels(TeamGame):
    """Matches of one against one for training."""

    def __init__(self, matches, game):
        super().__init__(matches, [len(DUELS[game].buttons)], players=2)
        self.matches = [Duel(game) for _ in range(matches)]
        self.fight = DUELS[game].fight

    def reset(self):
        for match in self.matches:
            match.reset()
        return np.stack([match.picture(player) for match in self.matches for player in (0, 1)])

    def step_wait(self):
        made, over = np.zeros((len(self.matches), 2), np.float32), np.zeros((len(self.matches), 2), bool)
        pictures, infos = [], [{} for _ in range(self.num_envs)]
        for m, (match, (first, second)) in enumerate(zip(self.matches, self.actions.reshape(-1, 2))):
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
        # Fighters learn only from the hits they land. If the ones they take counted too, they would stay away.
        self.own_points = (made if self.fight else points).reshape(-1)
        return np.stack(pictures), points.reshape(-1), over.reshape(-1), infos

    def get_images(self):
        return [match.screen for match in self.matches]
