"""Pokemon Red. The game is not included: put your own copy at roms/PokemonRed.gb."""
import hashlib
import io
import os
import random
import sys
import time
import warnings
from collections import deque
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
MAP_WIDTH = 0xD369
PEOPLE_LOOKS, PEOPLE_PLACES = 0xC102, 0xC204  # 16 bytes for each person or thing on a map, and the first is the agent
FIGHT = 0xD057  # 0 if there is none
HEALTH, FULL_HEALTH = 0xCFE6, 0xCFF4  # of the other Pokemon in a fight
FIRST_POKEMON = 0xD164
OPTIONS = 0xD355
STORY_EVENTS = 0xD747  # one bit per event
LAST_CENTER = 0xD719  # where a lost fight leads back to: home, or the place of the last Pokemon Center the agent used

# Lists in the game file
MAP_HEADERS, MAP_BANKS, TILESETS = 0x01AE, 0xC23D, 0xC7BE
CLIFFS, LEDGES = 0x0C7E, 0x1A6CF  # which tiles have a cliff between them, and which ones to jump down from

# One step ahead for every value of FACING: down, up, left and right
AHEAD = {0: (0, 1), 4: (0, -1), 8: (-1, 0), 12: (1, 0)}

# The numbers of the maps on the way to the second badge
PALLET_TOWN, VIRIDIAN_CITY, PEWTER_CITY, CERULEAN_CITY = 0, 1, 2, 3
ROUTE_1, ROUTE_2, ROUTE_3, ROUTE_4 = 12, 13, 14, 15
HOME, BEDROOM, LABORATORY, SHOP = 37, 38, 40, 42
VIRIDIAN_CENTER, PEWTER_CENTER, ROUTE_4_CENTER, CERULEAN_CENTER = 41, 58, 68, 64
SOUTH_GATE, FOREST, NORTH_GATE = 50, 51, 47
MT_MOON, MT_MOON_BELOW, MT_MOON_BOTTOM = 59, 60, 61
PEWTER_GYM, CERULEAN_GYM = 54, 65


def event(number):
    return lambda memory: memory[STORY_EVENTS + number // 8] >> (number % 8) & 1


def has_squirtle(memory):
    return memory[FIRST_POKEMON] == 177


def took_a_fossil(memory):
    return event(0x57E)(memory) or event(0x57F)(memory)


beat_brock, beat_misty = event(0x77), event(0xBF)


def healed_in(place):
    return lambda memory: memory[LAST_CENTER] == place


# The checkpoints: a map, the column and row to go to there, and what has to happen. If that is None, the checkpoint is
# reached when the agent is on the map of the next one and has a way to it. Some places are one step outside of the map,
# because that is where the agent leaves it.
CHECKPOINTS = (
    (BEDROOM, 7, 1, None),  # the stairs
    (HOME, 3, 8, None),  # the door
    (PALLET_TOWN, 10, -1, event(0x20)),  # Professor Oak comes and takes the agent to his laboratory
    (LABORATORY, 7, 3, has_squirtle),  # with another Pokemon, the agent gets no further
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
    (ROUTE_2, 3, 43, None),
    (SOUTH_GATE, 5, -1, None),
    (FOREST, 1, -1, None),
    (NORTH_GATE, 5, -1, None),
    (ROUTE_2, 8, -1, None),
    (PEWTER_CITY, 13, 25, None),
    (PEWTER_CENTER, 3, 2, healed_in(PEWTER_CITY)),
    (PEWTER_CENTER, 3, 8, None),
    (PEWTER_CITY, 16, 17, None),
    (PEWTER_GYM, 4, 1, beat_brock),
    (PEWTER_GYM, 4, 14, None),
    (PEWTER_CITY, 40, 18, None),
    (ROUTE_3, 59, -1, None),
    (ROUTE_4, 11, 5, None),
    (ROUTE_4_CENTER, 3, 2, healed_in(ROUTE_4)),
    (ROUTE_4_CENTER, 3, 8, None),
    (ROUTE_4, 18, 5, None),
    (MT_MOON, 5, 5, None),  # a ladder
    (MT_MOON_BELOW, 21, 17, None),
    (MT_MOON_BOTTOM, 13, 6, took_a_fossil),  # after beating the man who guards it
    (MT_MOON_BOTTOM, 5, 7, None),
    (MT_MOON_BELOW, 27, 3, None),
    (ROUTE_4, 90, 11, None),
    (CERULEAN_CITY, 19, 17, None),
    (CERULEAN_CENTER, 3, 2, healed_in(CERULEAN_CITY)),
    (CERULEAN_CENTER, 3, 8, None),
    (CERULEAN_CITY, 30, 19, None),
    (CERULEAN_GYM, 4, 2, beat_misty),
)

MARKER_AHEAD = 3  # so many steps on the way. With 4, it could be right behind a thin wall that the way leads around.
PATIENCE = 2400  # in training, a try ends when the agent has not got any further for so many steps
FULL_TRY = 24576  # everywhere else, it ends after so many steps, which is 2 hours and 45 minutes in the game


def read_game(rom):
    if not rom.exists():
        sys.exit(f"Pokemon Red is not included. Put your own copy of the game at {rom}")
    data = rom.read_bytes()
    if hashlib.sha1(data).hexdigest() != SHA1:
        sys.exit(f"{rom} is not the Pokemon Red version this code was written for (USA/Europe)")
    return data


def read_pointer(game_file, at, bank):
    """The game stores a place in its file as two bytes. From 0x4000 on, they count from the start of a bank."""
    address = game_file[at] + 256 * game_file[at + 1]
    return address if address < 0x4000 else address + 0x4000 * (bank - 1)


def read_rows(game_file, at, columns):
    """One of the game's own lists. After the last row comes a 0xFF."""
    rows = set()
    while game_file[at] != 0xFF:
        rows.add(tuple(game_file[at : at + columns]))
        at += columns
    return rows


def read_map(game_file, map_number):
    """The tile of every step on a map, the places of its doors and ladders, and the number of its tileset."""
    bank = game_file[MAP_BANKS + map_number]
    header = read_pointer(game_file, MAP_HEADERS + 2 * map_number, bank)
    tileset, height, width = game_file[header : header + 3]  # in blocks of 2 x 2 steps
    blocks_at = read_pointer(game_file, header + 3, bank)
    neighbours = game_file[header + 9].bit_count()  # one bit each for the maps to the north, south, west and east
    objects_at = read_pointer(game_file, header + 10 + 11 * neighbours, bank)
    doors_at = range(objects_at + 2, objects_at + 2 + 4 * game_file[objects_at + 1], 4)
    doors = {(game_file[at + 1], game_file[at]) for at in doors_at}

    tiles_bank = game_file[TILESETS + 12 * tileset]
    tiles_at = read_pointer(game_file, TILESETS + 12 * tileset + 1, tiles_bank)
    tiles = {}
    for row in range(2 * height):
        for column in range(2 * width):
            block = game_file[blocks_at + row // 2 * width + column // 2]
            # A step covers 2 x 2 of the 16 tiles of a block, and the lower left one counts.
            tile = 4 * (2 * (row % 2) + 1) + 2 * (column % 2)
            tiles[column, row] = game_file[tiles_at + 16 * block + tile]
    return tiles, doors, tileset


def find_way(game_file, *goal, people=()):
    """The shortest way to a goal from everywhere on its map: how many steps are left, and the next place to go to. It
    never leads across a door or a ladder, because stepping on one is taking it. Jumping down a ledge is one step."""
    map_number, column, row = goal
    tiles, doors, tileset = read_map(game_file, map_number)
    floor_at = read_pointer(game_file, TILESETS + 12 * tileset + 5, bank=0)
    floor = {tile for (tile,) in read_rows(game_file, floor_at, 1)}
    cliffs = [set(pair) for number, *pair in read_rows(game_file, CLIFFS, 3) if number == tileset]
    ledges = {ledge[:3] for ledge in read_rows(game_file, LEDGES, 4)} if tileset == 0 else {}
    way, queue = {goal: (0, goal)}, deque([(column, row)])
    while queue:
        x, y = queue.popleft()
        there = map_number, x, y
        steps = way[there][0] + 1
        for facing, (right, down) in AHEAD.items():
            spot, two_back = (x - right, y - down), (x - 2 * right, y - 2 * down)
            if (facing, tiles.get(two_back), tiles.get(spot)) in ledges:
                way[map_number, *spot] = steps, there  # for a moment, the agent is above the ledge
                spot = two_back
            elif tiles.get(spot) not in floor or {tiles[spot], tiles.get((x, y))} in cliffs:
                continue
            if (map_number, *spot) in people:
                continue
            if (map_number, *spot) not in way:
                way[map_number, *spot] = steps, there
                if spot not in doors or (x, y) not in tiles:  # the way only crosses a door where it leaves the map
                    queue.append(spot)
    return way


def follow(way, place):
    """The next few places on a way. At its end, it stays there."""
    places = []
    for _ in range(MARKER_AHEAD):
        _, place = way[place]
        places.append(place)
    return places


class PokemonRed(gym.Env):
    """The story up to the second badge, from checkpoint to checkpoint. A marker in the picture shows the way."""

    BUTTONS = ("down", "left", "right", "up", "a", "b")  # no Start or Select, so the agent stays out of the main menu
    observation_space = PICTURE
    action_space = gym.spaces.Discrete(len(BUTTONS))
    render_mode = "rgb_array"

    def __init__(self, rom=ROM, saves=None):
        """In training, saves is the folder for the saved games of all copies."""
        # Given a path instead of the bytes, PyBoy would load the save file next to the game, if there is one.
        self.game_file = read_game(rom)
        self.game = PyBoy(io.BytesIO(self.game_file), window="null", sound_emulated=False)
        self.game.set_emulation_speed(0)  # as fast as possible
        self.memory = self.game.memory
        self._skip_intro()
        self.new_game = self._state()
        self.ways = [find_way(self.game_file, *place) for *place, _ in CHECKPOINTS]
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
        """A quarter of the tries in training start a new game. Half of the others continue from the furthest checkpoint
        that any copy has reached. The rest practise what is hard: the longer no copy has reached a checkpoint, the more
        likely they begin at the one before it."""
        files = sorted(self.saves.glob("*.state"), key=lambda file: int(file.stem))
        if not files or random.random() < 0.25:
            return None  # a new game
        if len(files) == 1 or random.random() < 0.5:
            return files[-1]
        seconds_ago = [time.time() - file.stat().st_mtime + 1 for file in files[1:]]  # + 1, so that it is never 0
        return random.choices(files[:-1], weights=seconds_ago)[0]

    def _number(self, address):
        return 256 * self.memory[address] + self.memory[address + 1]

    def _place(self):
        return self.memory[MAP], self.memory[X], self.memory[Y]

    def _way(self):
        """The way to the next checkpoint, or else to the last one that can be reached from here. In a wrong house or on
        a wrong road, that is back to where the agent came in."""
        place = self._place()
        for way in (*self.ways[self.reached :: -1], *self.ways_out):
            if place in way:
                return way
        way_out = find_way(self.game_file, *self._way_in())
        way_out.setdefault(place, (0, place))  # there is no way while the agent jumps down to another map
        self.ways_out.append(way_out)
        return way_out

    def _way_in(self):
        """Where the agent has just come in: one step behind it, or right where it stands if it came by a ladder."""
        map_number, column, row = self._place()
        right, down = AHEAD[self.memory[FACING]]
        behind = column - right, row - down
        tiles, doors, _ = read_map(self.game_file, map_number)
        if (column, row) in doors and behind in tiles:
            return map_number, column, row
        return map_number, *behind

    def _people(self):
        """Where somebody stands or something lies on the screen. Here, the game counts columns and rows from 4."""
        return {(self.memory[MAP], self.memory[PEOPLE_PLACES + n + 1] - 4, self.memory[PEOPLE_PLACES + n] - 4)
                for n in range(16, 256, 16) if self.memory[PEOPLE_LOOKS + n] != 0xFF}

    def _marked(self):
        """The column and row of the marker: a few steps ahead on the way, or at its end. If somebody stands in the way,
        it leads around them."""
        place, way = self._place(), self._way()
        ahead, people = follow(way, place), self._people()
        if people.intersection(ahead):
            goal = next(iter(way))  # a way begins with it
            around = find_way(self.game_file, *goal, people=people)
            if place in around:
                ahead = follow(around, place)
        return ahead[-1][1:]

    def _reached_next(self):
        if self.reached == len(CHECKPOINTS):
            return False
        has_happened = CHECKPOINTS[self.reached][-1]
        if has_happened is None:
            return self._place() in self.ways[self.reached + 1]
        return has_happened(self.memory)

    def _points_for_checkpoints(self):
        """1 for each, and 5 for a gym leader."""
        points = 0
        while self._reached_next():
            points += 5 if CHECKPOINTS[self.reached][-1] in (beat_brock, beat_misty) else 1
            self.reached += 1
            self.closest, self.waiting = np.inf, 0
        return points

    def _points_for_hits(self):
        """1 for beating a Pokemon, where every hit already pays a part."""
        points = health = 0
        if self.memory[FIGHT]:
            full = self._number(FULL_HEALTH)
            health = self._number(HEALTH) / full if full else 0  # when the very first fight starts, full is still 0
            points = max(0, self.health - health)
        self.health = health  # 0 after a fight, and that pays nothing: the agent may have run away
        return points

    def _points_for_steps(self):
        """0.05 for every step closer to the end of the way, and as much taken away for every step back. Closer to the
        next checkpoint than ever before pays double."""
        way = self._way()
        steps, _ = way[self._place()]
        closer = self.steps - steps if way is self.way else 0
        self.way, self.steps = way, steps
        if self.reached < len(CHECKPOINTS) and way is self.ways[self.reached] and steps < self.closest:
            if self.closest < np.inf:
                closer += self.closest - steps
            self.closest, self.waiting = steps, 0
        return 0.05 * closer

    def _points(self):
        return self._points_for_checkpoints() + self._points_for_hits() + self._points_for_steps()

    def _picture(self):
        """The screen, with the marker: a black square with a white centre."""
        picture = shrink(self.render())
        if not self.memory[FIGHT]:
            column, row = self._marked()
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
        self.ways_out = []  # of the wrong houses and roads in this try
        self.way = None  # the one the agent is on
        self.steps = 0  # left on this way
        self.closest = np.inf  # the fewest steps to the next checkpoint so far
        self.waiting = 0  # steps since it last reached a checkpoint or got closer to the next one than ever before
        self.health = 0  # of the other Pokemon in a fight, from 0 to 1
        self._points()  # nothing yet, but from here on, every step counts
        return self._picture(), {}

    def step(self, button):
        old_map, old_reached = self.memory[MAP], self.reached
        self._press(self.BUTTONS[button])
        if self.memory[MAP] != old_map:
            self.game.tick(60, render=True)  # a second, until the new map is there
        self.waiting += 1
        points = self._points()
        badge = self.reached == len(CHECKPOINTS)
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
