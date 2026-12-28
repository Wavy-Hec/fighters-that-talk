"""Doom levels made for learning agents. The free Freedoom art comes with the vizdoom package."""
import signal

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

# In 2v2 Doom and in these levels, a player makes one choice from each row with every step, or none. So it can walk,
# turn and shoot at the same time. In the other two levels it presses one button at a time.
FULL_CONTROLS = (LEVELS["doom-corridor"], LEVELS["doom-deathmatch"], LEVELS["doom-health"])
CONTROLS = (
    ("MOVE_FORWARD", "MOVE_BACKWARD"),
    ("MOVE_LEFT", "MOVE_RIGHT"),
    ("TURN_LEFT", "TURN_RIGHT"),
    ("ATTACK",),
)
BUTTONS = [button for row in CONTROLS for button in row]
CHOICES = [len(row) + 1 for row in CONTROLS]  # how many options there are in each row


def pressed(choices):
    """Which of the BUTTONS are down, if a player makes these choices."""
    return [choice == n for choice, row in zip(choices, CONTROLS) for n in range(1, len(row) + 1)]


class MedkitPoints(gym.Wrapper):
    """Adds 1 point for every bit of health picked up. The health level itself pays the same for every moment
    alive, and the agent cannot see its health, so it never found out what medkits are for."""

    def reset(self, **options):
        seen, info = self.env.reset(**options)
        self.health = seen["gamevariables"][0]
        return seen, info

    def step(self, button):
        seen, points, over, out_of_time, info = self.env.step(button)
        before, self.health = self.health, seen["gamevariables"][0]
        return seen, points + max(0, self.health - before), over, out_of_time, info


class Doom(gym.Wrapper):
    """The agent sees the screen, and every step holds its buttons for 4 tics."""

    observation_space = PICTURE

    def __init__(self, game, repeat):
        super().__init__(game)
        self.repeat = repeat  # how often to press the buttons, if one press is shorter than a step

    def reset(self, **options):
        seen, info = self.env.reset(**options)
        self.frames = [seen["screen"]]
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
        # Doom says "over" at the time limit too. Only dying or winning should count as a real ending, or the agent
        # learns that surviving to the end is as bad as being killed.
        return self.picture, points, over and not out_of_time, out_of_time, info


def make(level, smooth=False):
    """Start a level. If it is smooth, Doom draws every tic, for films."""
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # "kill" works like Ctrl+C, so it also closes Doom
    # Holding a button for 4 tics in one go is fastest, but then Doom only draws the last one. A film needs them all,
    # so then every tic is a press of its own.
    tics, repeat = (1, TICS) if smooth else (TICS, 1)
    options = {"frame_skip": tics, "render_mode": "rgb_array"}
    if level in FULL_CONTROLS:
        game = gym.make(level, max_buttons_pressed=0, available_buttons=BUTTONS, **options)
        game = TransformAction(game, pressed, gym.spaces.MultiDiscrete(CHOICES))
    else:
        game = gym.make(level, max_buttons_pressed=1, **options)
    if level == LEVELS["doom-health"]:
        game = MedkitPoints(game)
    return Monitor(Doom(game, repeat))
