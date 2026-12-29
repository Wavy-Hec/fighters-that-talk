"""The solo Doom levels. They come with the vizdoom package, and so does the free Freedoom art."""
import signal
from pathlib import Path

import gymnasium as gym
import vizdoom.gymnasium_wrapper  # importing it adds the Doom levels to gymnasium
from gymnasium.wrappers import TransformAction
from stable_baselines3.common.monitor import Monitor

from .common import PICTURE, shrink

LEVELS = {
    "doom-basic": "VizdoomBasic-v1",
    "doom-defend": "VizdoomDefendCenter-v1",
    "doom-corridor": "VizdoomDeadlyCorridor-v1",
    "doom-health": "VizdoomHealthGathering-v1",
    "doom-deathmatch": "VizdoomDeathmatch-v1",
}
TICS = 4  # each button is held for 4 of Doom's 35 tics per second

# In these levels the agent can press one button from every row of CONTROLS at once, in the others one at a time.
FULL_CONTROLS = (LEVELS["doom-corridor"], LEVELS["doom-deathmatch"], LEVELS["doom-health"])
CONTROLS = (
    ("MOVE_FORWARD", "MOVE_BACKWARD"),
    ("MOVE_LEFT", "MOVE_RIGHT"),
    ("TURN_LEFT", "TURN_RIGHT"),
    ("ATTACK",),
)
BUTTONS = [button for row in CONTROLS for button in row]
CHOICES = [len(row) + 1 for row in CONTROLS]  # one more for pressing none of them


def pressed(choices):
    """Which of the BUTTONS are down, if a player makes these choices."""
    return [choice == n for choice, row in zip(choices, CONTROLS) for n in range(1, len(row) + 1)]


# Without these points, the agent never found out that health and bullets matter, because it cannot see either.
EXTRA_POINTS = {
    LEVELS["doom-health"]: lambda change: max(0, change),
    LEVELS["doom-defend"]: lambda change: min(0, change) / 4,
}


class ExtraPoints(gym.Wrapper):
    """Adds points when the first number that a level reports changes: health in doom-health, bullets in doom-defend."""

    def __init__(self, game, points):
        super().__init__(game)
        self.points = points

    def reset(self, **options):
        seen, info = self.env.reset(**options)
        self.number = seen["gamevariables"][0]
        return seen, info

    def step(self, button):
        seen, points, over, out_of_time, info = self.env.step(button)
        if not (over or out_of_time):  # once a try has ended, every number is 0
            before, self.number = self.number, seen["gamevariables"][0]
            points += self.points(self.number - before)
        return seen, points, over, out_of_time, info


class Doom(gym.Wrapper):
    """Turns the screen into the agent's picture, and keeps the frames of the last step for films."""

    observation_space = PICTURE

    def __init__(self, game, repeat):
        super().__init__(game)
        self.repeat = repeat
        self.frames = []

    def reset(self, **options):
        seen, info = self.env.reset(**options)
        self.frames.append(seen["screen"])  # after the end of the last try, so films show that too
        self.picture = shrink(seen["screen"])
        return self.picture, info

    def step(self, button):
        points, self.frames = 0.0, []
        for _ in range(self.repeat):
            seen, earned, over, out_of_time, info = self.env.step(button)
            points += earned
            if over or out_of_time:
                break  # the screen goes blank once a try has ended, so keep the last real picture
            self.frames.append(seen["screen"])
            self.picture = shrink(seen["screen"])
        # Doom also says "over" at the time limit. If that counted as dying, surviving would look just as bad.
        return self.picture, points, over and not out_of_time, out_of_time, info


def make(level, smooth=False):
    """Start a level. With smooth=True, Doom draws every tic, for films."""
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # "kill" works like Ctrl+C, so it also closes Doom
    Path("_vizdoom").mkdir(exist_ok=True)  # Doom does this too, but if two copies do it at once, one crashes
    # One press of 4 tics is faster than 4 presses of one tic, but then Doom only draws the last tic.
    tics, repeat = (1, TICS) if smooth else (TICS, 1)
    options = {"frame_skip": tics, "render_mode": "rgb_array"}
    if level in FULL_CONTROLS:
        game = gym.make(level, max_buttons_pressed=0, available_buttons=BUTTONS, **options)
        game = TransformAction(game, pressed, gym.spaces.MultiDiscrete(CHOICES))
    else:
        game = gym.make(level, max_buttons_pressed=1, **options)
    if level in EXTRA_POINTS:
        game = ExtraPoints(game, EXTRA_POINTS[level])
    return Monitor(Doom(game, repeat))
