"""Pokemon Red. The game is NOT included: put your own copy at roms/PokemonRed.gb."""
import hashlib
import io
from pathlib import Path

import gymnasium as gym
from pyboy import PyBoy
from stable_baselines3.common.monitor import Monitor

from .common import PICTURE, shrink

ROM = Path(__file__).parent.parent / "roms" / "PokemonRed.gb"
SHA1 = "ea9bcae617fdf159b045185467ae58b2e4a48b9a"

# Where the game keeps these things in its memory.
MAP, X, Y, MAP_WIDTH = 0xD35E, 0xD362, 0xD361, 0xD369
BADGES = 0xD356
PARTY_LEVELS = (0xD18C, 0xD1B8, 0xD1E4, 0xD210, 0xD23C, 0xD268)
STORY_EVENTS = slice(0xD747, 0xD887)  # one bit per thing that has happened in the story
BEDROOM = 38

# How long one try lasts before it starts again: about 14 minutes of game time, enough to get the
# first Pokemon. Raise it (to 16384, say) and train with --resume to go further into the story.
PRESSES_PER_TRY = 2048


def read_game(rom):
    if not rom.exists():
        raise FileNotFoundError(f"Pokemon Red is not included. Put your own copy of the game at {rom}")
    data = rom.read_bytes()
    if hashlib.sha1(data).hexdigest() != SHA1:
        raise ValueError(f"{rom} is not the Pokemon Red version this code was written for (USA/Europe)")
    return data


class PokemonRed(gym.Env):
    """Each try starts in the bedroom of a new game."""

    # No Start or Select, which keeps the agent out of the main menu.
    BUTTONS = ("down", "left", "right", "up", "a", "b")
    observation_space = PICTURE
    action_space = gym.spaces.Discrete(len(BUTTONS))
    metadata = {"render_modes": ["rgb_array"]}
    render_mode = "rgb_array"

    def __init__(self, rom=ROM, max_steps=PRESSES_PER_TRY):
        self.max_steps = max_steps
        # Handing over the bytes instead of the path means no save files appear next to the game.
        self.game = PyBoy(io.BytesIO(read_game(rom)), window="null", sound_emulated=False)
        self.game.set_emulation_speed(0)  # as fast as possible
        self._skip_intro()
        self.bedroom = io.BytesIO()
        self.game.save_state(self.bedroom)

    def _press(self, button):
        """Tap a button and wait: 24 frames, about the time it takes to walk one tile."""
        self.game.button_press(button)
        self.game.tick(8, render=False)
        self.game.button_release(button)
        self.game.tick(15, render=False)
        self.game.tick(1, render=True)

    def _skip_intro(self):
        memory = self.game.memory
        while memory[MAP] != BEDROOM:  # title screen, then New Game
            self._press("a")
            self._press("start")
        while memory[MAP_WIDTH] == 0:  # Professor Oak's speech, picking the name RED on the way
            for button in ("down", "a", "start"):
                self._press(button)
        for _ in range(6):  # let the bedroom fade in and close any open menu
            self._press("b")

    def _total(self):
        """Every rule for earning points, in one place."""
        memory = self.game.memory
        self.visited.add((memory[MAP], memory[X], memory[Y]))
        return (
            0.1 * len(self.visited)  # each new tile walked on
            + 1.0 * sum(memory[level] for level in PARTY_LEVELS)  # each level across the team
            + 2.0 * sum(byte.bit_count() for byte in memory[STORY_EVENTS])  # each story event
            + 10.0 * memory[BADGES].bit_count()  # each gym badge
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.bedroom.seek(0)
        self.game.load_state(self.bedroom)
        self.game.tick(1, render=True)
        self.visited, self.steps = set(), 0
        self.best = self._total()
        return shrink(self.render()), {}

    def step(self, button):
        self._press(self.BUTTONS[button])
        self.steps += 1
        total = self._total()
        points = max(0.0, total - self.best)  # only progress counts; nothing is ever taken away
        self.best = max(self.best, total)
        return shrink(self.render()), points, False, self.steps >= self.max_steps, {}

    def render(self):
        return self.game.screen.ndarray[:, :, :3].copy()

    def close(self):
        self.game.stop(save=False)


def make():
    return Monitor(PokemonRed())
