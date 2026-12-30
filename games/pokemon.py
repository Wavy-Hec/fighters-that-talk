"""Pokemon Red. The game is not included: put your own copy at roms/PokemonRed.gb."""
import hashlib
import io
import os
import random
import sys
import time
import warnings
from collections import deque
from itertools import takewhile
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium.wrappers import TimeLimit
from stable_baselines3.common.monitor import Monitor

from .common import PICTURE, shrink

with warnings.catch_warnings(action="ignore"):  # the only warning says which SDL2 PyBoy uses
    from pyboy import PyBoy

ROM = Path(__file__).parent.parent / "roms" / "PokemonRed.gb"
SHA1 = "ea9bcae617fdf159b045185467ae58b2e4a48b9a"  # of the USA/Europe version

# Addresses in the game's memory, from https://github.com/pret/pokered
MAP, X, Y, FACING = 0xD35E, 0xD362, 0xD361, 0xC109
MAP_WIDTH, MAP_HEIGHT, MAP_BLOCKS, TILESET = 0xD369, 0xD368, 0xC6E8, 0xD52B
FIGHT, HEALTH, FULL_HEALTH = 0xD057, 0xCFE6, 0xCFF4  # the health of the other Pokemon in a fight
OPTIONS = 0xD355
STORY_EVENTS = 0xD747  # one bit per event
LAST_CENTER = 0xD719  # where a lost fight leads back to: home, or the city of the last Pokemon Center the agent used

# One step ahead for every value of FACING: down, up, left and right
AHEAD = {0: (0, 1), 4: (0, -1), 8: (-1, 0), 12: (1, 0)}

# The numbers of the maps on the way to the first badge
PALLET_TOWN, VIRIDIAN_CITY, PEWTER_CITY, ROUTE_1, ROUTE_2 = 0, 1, 2, 12, 13
HOME, BEDROOM, LABORATORY, SHOP, GYM = 37, 38, 40, 42, 54
VIRIDIAN_CENTER, PEWTER_CENTER = 41, 58
SOUTH_GATE, FOREST, NORTH_GATE = 50, 51, 47
ROUTE_2_SOUTH = -ROUTE_2  # only the forest connects the two parts of Route 2, so here they are two maps


def event(number):
    return lambda memory: memory[STORY_EVENTS + number // 8] >> (number % 8) & 1


def healed_in(city):
    return lambda memory: memory[LAST_CENTER] == city


# The checkpoints: a map, the column and row to go to there, and what has to happen. If that is None, the checkpoint is
# reached when the agent is on the map of the next one. Some rows are one step outside of the map, because that is where
# the agent leaves it.
CHECKPOINTS = (
    (BEDROOM, 7, 1, None),  # the stairs
    (HOME, 3, 8, None),  # the door
    (PALLET_TOWN, 10, -1, event(0x20)),  # Professor Oak comes and takes the agent to his laboratory
    (LABORATORY, 7, 3, event(0x22)),  # the first Pokemon
    (LABORATORY, 5, 12, None),
    (PALLET_TOWN, 10, -1, None),
    (ROUTE_1, 10, -1, None),
    (VIRIDIAN_CITY, 29, 19, None),
    (SHOP, 2, 5, event(0x39)),  # a parcel for Professor Oak
    (SHOP, 3, 8, None),
    (VIRIDIAN_CITY, 20, 36, None),
    (ROUTE_1, 10, 36, None),
    (PALLET_TOWN, 12, 11, None),
    (LABORATORY, 5, 2, event(0x25)),  # he takes the parcel and hands over a Pokedex, and that opens the way north
    (LABORATORY, 5, 12, None),
    (PALLET_TOWN, 10, -1, None),
    (ROUTE_1, 10, -1, None),
    (VIRIDIAN_CITY, 23, 25, None),
    (VIRIDIAN_CENTER, 3, 2, healed_in(VIRIDIAN_CITY)),  # the nurse
    (VIRIDIAN_CENTER, 3, 8, None),
    (VIRIDIAN_CITY, 18, -1, None),
    (ROUTE_2_SOUTH, 3, 43, None),
    (SOUTH_GATE, 5, -1, None),
    (FOREST, 1, -1, None),
    (NORTH_GATE, 5, -1, None),
    (ROUTE_2, 8, -1, None),
    (PEWTER_CITY, 13, 25, None),
    (PEWTER_CENTER, 3, 2, healed_in(PEWTER_CITY)),
    (PEWTER_CENTER, 3, 8, None),
    (PEWTER_CITY, 16, 17, None),
    (GYM, 4, 1, event(0x77)),  # Brock is beaten
)

PATIENCE = 800  # in training, a try ends when the agent has not got any further for so many steps
FULL_TRY = 8192  # everywhere else, it ends after so many steps, which is 55 minutes in the game


def read_game(rom):
    if not rom.exists():
        sys.exit(f"Pokemon Red is not included. Put your own copy of the game at {rom}")
    data = rom.read_bytes()
    if hashlib.sha1(data).hexdigest() != SHA1:
        sys.exit(f"{rom} is not the Pokemon Red version this code was written for (USA/Europe)")
    return data


def walking_distances(memory, target):
    """The steps to the target from everywhere on this map, read from the game's own map. Ledges count as walls."""
    width, height = memory[MAP_WIDTH], memory[MAP_HEIGHT]  # in blocks of 2 x 2 steps
    bank = memory[TILESET]
    tiles_at = memory[TILESET + 1] + 256 * memory[TILESET + 2]  # where the game lists the 16 tiles of every block
    floor_at = memory[TILESET + 5] + 256 * memory[TILESET + 6]  # where it lists the tiles to walk on, up to a 0xFF
    floor = set(takewhile(lambda tile: tile != 0xFF, memory[floor_at : floor_at + 64]))

    def can_walk(x, y):
        if not (0 <= x < 2 * width and 0 <= y < 2 * height):
            return False
        block = memory[MAP_BLOCKS + (y // 2 + 3) * (width + 6) + x // 2 + 3]  # there are 3 more blocks on every side
        # A step covers 2 x 2 of the 16 tiles, and the lower left one counts.
        tile = 4 * (2 * (y % 2) + 1) + 2 * (x % 2)
        return memory[bank, tiles_at + 16 * block + tile] in floor

    distances, queue = {target: 0}, deque([target])
    while queue:
        x, y = queue.popleft()
        for spot in ((x, y - 1), (x, y + 1), (x - 1, y), (x + 1, y)):
            if spot not in distances and can_walk(*spot):
                distances[spot] = distances[x, y] + 1
                queue.append(spot)
    return distances


class PokemonRed(gym.Env):
    """The story up to the first badge, from checkpoint to checkpoint. A marker in the picture shows the next one."""

    BUTTONS = ("down", "left", "right", "up", "a", "b")  # no Start or Select, so the agent stays out of the main menu
    observation_space = PICTURE
    action_space = gym.spaces.Discrete(len(BUTTONS))
    render_mode = "rgb_array"

    def __init__(self, rom=ROM, saves=None):
        """In training, saves is the folder for the saved games of all copies."""
        # Given a path instead of the bytes, PyBoy would load the save file next to the game, if there is one.
        self.game = PyBoy(io.BytesIO(read_game(rom)), window="null", sound_emulated=False)
        self.game.set_emulation_speed(0)  # as fast as possible
        self.memory = self.game.memory
        self._skip_intro()
        self.new_game = self._state()
        self.saves = saves
        if saves:
            saves.mkdir(parents=True, exist_ok=True)

    def _press(self, button):
        """Tap a button and wait: 24 frames, about the time it takes to walk one step."""
        self.game.button_press(button)
        self.game.tick(8, render=False)
        self.game.button_release(button)
        self.game.tick(15, render=False)
        self.game.tick(1, render=True)

    def _skip_intro(self):
        while self.memory[MAP] != BEDROOM:  # title screen, then New Game
            self._press("a")
            self._press("start")
        # Professor Oak's speech, with RED as the name. The bedroom has no width until it is on the screen.
        while self.memory[MAP_WIDTH] == 0:
            for button in ("down", "a", "start"):
                self._press(button)
        for _ in range(6):  # let the bedroom fade in and close any open menu
            self._press("b")
        self.memory[OPTIONS] = 0b10000001  # fast text and no animations in fights

    def _state(self):
        state = io.BytesIO()
        self.game.save_state(state)
        return state.getvalue()

    def _save(self):
        """Keep the latest saved game for every checkpoint."""
        new = self.saves / f"{self.reached}.{os.getpid()}"  # renamed once it is complete, because other copies read it
        new.write_bytes(self._state())
        new.replace(self.saves / f"{self.reached}.state")

    def _pick_save(self):
        """Half of the tries in training start a new game. A quarter continue from the furthest checkpoint that any copy
        has reached. The others practise what is hard: the longer no copy has reached a checkpoint, the more likely they
        begin at the one before it."""
        files = sorted(self.saves.glob("*.state"), key=lambda file: int(file.stem))
        if not files or random.random() < 0.5:
            return None  # a new game
        if len(files) == 1 or random.random() < 0.5:
            return files[-1]
        seconds_ago = [time.time() - file.stat().st_mtime + 1 for file in files[1:]]  # + 1, so that it is never 0
        return random.choices(files[:-1], weights=seconds_ago)[0]

    def _map(self):
        south = self.memory[MAP] == ROUTE_2 and self.memory[Y] >= 43
        return ROUTE_2_SOUTH if south else self.memory[MAP]

    def _target(self):
        """The column and row to go to on this map: the next checkpoint, or else the last one that was here. If the map
        isn't on the way, that is back out."""
        for map_number, column, row, _ in reversed(CHECKPOINTS[: self.reached + 1]):
            if map_number == self._map():
                return column, row
        return self.ways_out[self._map()]

    def _remember_way_out(self):
        """The way out of a new map is one step behind the agent, where it came in."""
        if self._map() not in self.ways_out:
            right, down = AHEAD[self.memory[FACING]]
            self.ways_out[self._map()] = self.memory[X] - right, self.memory[Y] - down

    def _reached_next(self):
        if self.reached == len(CHECKPOINTS):
            return False
        has_happened = CHECKPOINTS[self.reached][-1]
        if has_happened is None:
            return self._map() == CHECKPOINTS[self.reached + 1][0]
        return has_happened(self.memory)

    def _points(self):
        """Keep track of how far the agent is, and return the points for what is new: 1 for a checkpoint, 0.1 for every
        step closer to the next one, and 1 for beating a Pokemon, where every hit already pays a part."""
        points = 0
        health = 0
        if self.memory[FIGHT]:
            left, full = (256 * self.memory[n] + self.memory[n + 1] for n in (HEALTH, FULL_HEALTH))
            health = left / full if full else 0  # at the start of the very first fight, full is still 0
            points += max(0, self.health - health)
        self.health = health  # 0 after a fight, and that pays nothing: the agent may have run away
        while self._reached_next():
            points += 1
            self.reached += 1
            self.closest = None
        if self.reached < len(CHECKPOINTS) and self._map() == CHECKPOINTS[self.reached][0]:
            spot = self.memory[X], self.memory[Y]
            if self.closest is None:  # the first time since the last checkpoint
                self.distances = walking_distances(self.memory, self._target())
                self.closest = self.distances.get(spot)
            distance = self.distances.get(spot)  # None on a ledge, or between two of them
            if distance is not None and distance < self.closest:
                points += 0.1 * (self.closest - distance)
                self.closest = distance
        return points

    def _picture(self):
        """The screen, with a marker at the target: a black square with a white centre. If the target is not on the
        screen, the marker is at the edge."""
        picture = shrink(self.render())
        if not self.memory[FIGHT]:
            column, row = self._target()
            # The agent is always at 34, 35, and a step is 8.4 x 9.3 pixels.
            left = int(np.clip(34 + 8.4 * (column - self.memory[X]), 0, 76))
            top = int(np.clip(35 + 9.3 * (row - self.memory[Y]), 0, 76))
            picture[top : top + 8, left : left + 8] = 0
            picture[top + 2 : top + 6, left + 2 : left + 6] = 255
        return picture

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        save = self._pick_save() if self.saves else None
        self.reached = int(save.stem) if save else 0  # how many checkpoints
        self.game.load_state(io.BytesIO(save.read_bytes() if save else self.new_game))
        self.game.tick(1, render=True)
        self.ways_out = {}  # of all maps in this try
        self._remember_way_out()
        self.health = 0  # of the other Pokemon in a fight, from 0 to 1
        self.closest = None  # the shortest distance to the next checkpoint so far
        self.waiting = 0  # steps since it last reached a checkpoint or got closer to the next one
        self._points()  # nothing yet, but from here on, every step closer counts
        return self._picture(), {}

    def step(self, button):
        old_map, old_reached, old_closest = self.memory[MAP], self.reached, self.closest
        self._press(self.BUTTONS[button])
        if self.memory[MAP] != old_map:
            self.game.tick(60, render=True)  # a second, until the new map is there
        self._remember_way_out()
        points = self._points()
        badge = self.reached == len(CHECKPOINTS)
        got_further = self.reached > old_reached or self.closest != old_closest
        self.waiting = 0 if got_further else self.waiting + 1
        if self.saves and self.reached > old_reached and not badge:
            self._save()
        out_of_time = self.saves is not None and self.waiting == PATIENCE
        return self._picture(), points, badge, out_of_time, {}

    def render(self):
        return self.game.screen.ndarray[:, :, :3].copy()

    def close(self):
        self.game.stop(save=False)


def make(saves=None):
    game = PokemonRed(saves=saves)
    return Monitor(game if saves else TimeLimit(game, FULL_TRY))
