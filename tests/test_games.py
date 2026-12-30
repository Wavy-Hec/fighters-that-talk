"""The solo games: what the agent sees, what earns points, and when a try ends."""
import os
import random
import subprocess
import time
from functools import partial
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import vizdoom as vzd
from stable_baselines3 import PPO

import watch
from games import ALL_GAMES, SOLO_GAMES, find_agent, open_games, pokemon, screens
from games.common import shrink
from games.pokemon import ROM, PokemonRed

ROOT = Path(__file__).parent.parent
needs_pokemon = pytest.mark.skipif(not ROM.exists(), reason="needs your own copy of Pokemon Red")


@pytest.mark.parametrize("name", sorted(SOLO_GAMES))
def test_solo_game(name):
    if name == "pokemon" and not ROM.exists():
        pytest.skip("needs your own copy of Pokemon Red")
    game = SOLO_GAMES[name]()
    picture, _ = game.reset(seed=0)
    if hasattr(game.action_space, "n"):
        first, last = 0, game.action_space.n - 1
    else:  # some Doom levels let the agent press several buttons at once
        last = game.action_space.nvec - 1
        first = np.zeros_like(last)
    for button in (first, last, first):
        assert picture.shape == (84, 84, 1)
        assert picture.dtype == np.uint8
        picture, points, _, _, _ = game.step(button)
        assert np.isfinite(points)
    assert game.render().ndim == 3, "GIFs need the full colour screen"
    game.close()


@pytest.mark.parametrize("name", sorted(ALL_GAMES))
def test_every_game_comes_with_an_agent(name, tmp_path):
    file, whose = find_agent(tmp_path, name)
    assert whose.startswith("the agent that comes with the project")
    agent = PPO.load(file)
    assert agent._last_obs is agent._last_original_obs is None, "a saved agent must not hold pictures from the game"
    if name == "pokemon" and not ROM.exists():
        pytest.skip("needs your own copy of Pokemon Red")
    games = open_games(name, copies=1)
    try:
        assert agent.action_space == games.action_space
        pictures = games.reset()
        for _ in range(3):
            pictures, *_ = games.step(agent.predict(pictures)[0])
    finally:
        games.close()


def test_a_new_game_without_an_agent(tmp_path, monkeypatch):
    monkeypatch.setattr("games.INCLUDED", tmp_path)
    with pytest.raises(SystemExit, match="Train one first: python train.py pong"):
        find_agent(tmp_path / "runs", "pong")


def test_your_own_agent_comes_first(tmp_path):
    (tmp_path / "pong").mkdir()
    (tmp_path / "pong" / "agent.zip").touch()
    assert find_agent(tmp_path, "pong") == (tmp_path / "pong" / "agent.zip", f"the agent in {tmp_path / 'pong'}")


@pytest.mark.parametrize("name", ["frogger", "mario-bros", "ms-pacman"])
def test_people_see_everything_that_agents_see(name):
    """These games draw some things only in every other frame."""
    games = open_games(name, copies=1, filming=True)
    agent_sees, people_see = [], []

    def predict(pictures):
        agent_sees.append(pictures[0, :, :, -1:])
        return np.array([1]), None  # up, or a jump in Mario Bros.

    for screen in islice(screens(games, SimpleNamespace(predict=predict)), 200):
        people_see.append(shrink(screen))
    games.close()
    # The agent's first picture is from before the first step, and people do not see that one.
    missing = [(agent.astype(int) - people > 60).any() for agent, people in zip(agent_sees[1:], people_see)]
    assert np.mean(missing) < 0.05


def test_clips_can_show_what_the_words_mean():
    games = open_games("pong-2v2-talk", copies=1, filming=True)
    agent = SimpleNamespace(predict=lambda pictures: (np.zeros((4, 2), int), None), best_words=[0, 6, 7, 4])
    next(screens(games, agent))
    games.close()
    assert games.unwrapped.best_words == [0, 6, 7, 4]


@pytest.mark.parametrize("name", ["doom-basic", "doom-2v2", "doom-crew", "pokemon"])
def test_the_window_has_the_shape_of_the_screen(name):
    if name == "pokemon" and not ROM.exists():
        pytest.skip("needs your own copy of Pokemon Red")
    games = open_games(name, copies=1, filming=True)
    agent = SimpleNamespace(predict=lambda pictures: ([games.action_space.sample()] * len(pictures), None))
    height, width, _ = next(screens(games, agent)).shape
    games.close()
    window_width, window_height = watch.window_size(name)
    assert window_width / window_height == pytest.approx(width / height)


def test_a_film_shows_the_end_of_a_try():
    """The next try starts in the same step in which the last one ends."""
    games = open_games("doom-basic", copies=1, filming=True)
    games.reset()
    over = [False]
    while not over[0]:
        _, _, over, _ = games.step(np.array([0]))  # do nothing until the time limit
    frames = games.get_attr("frames")[0]
    games.close()
    assert len(frames) == 4  # the last 3 tics that Doom drew, and the first screen of the next try


def test_first_start_in_a_new_folder(tmp_path, monkeypatch):
    """If several copies of Doom try to create _vizdoom at once, one of them crashes."""
    monkeypatch.chdir(tmp_path)
    make, ready = gym.make, []

    def watched_make(*args, **options):
        ready.append(Path("_vizdoom").is_dir())
        return make(*args, **options)

    monkeypatch.setattr("games.doom.gym.make", watched_make)
    SOLO_GAMES["doom-basic"]().close()
    assert ready == [True]


def test_doom_basic_has_one_button_at_a_time():
    game = SOLO_GAMES["doom-basic"]()
    assert game.action_space.n == 4  # nothing, left, right, shoot
    game.close()


@pytest.mark.parametrize("name", ["doom-corridor", "doom-deathmatch", "doom-health"])
def test_walk_turn_and_shoot_at_the_same_time(name):
    game = SOLO_GAMES[name]()
    game.reset(seed=0)
    game.step(np.array([1, 2, 1, 1]))
    player = game.unwrapped.game
    pressed = zip(player.get_available_buttons(), player.get_last_action())
    assert {button.name for button, down in pressed if down} == {"MOVE_FORWARD", "MOVE_RIGHT", "TURN_LEFT", "ATTACK"}
    game.close()


def test_doom_time_limit_is_not_death():
    game = SOLO_GAMES["doom-basic"]()
    game.reset(seed=0)
    total = 0
    for _ in range(100):  # do nothing until the level's 300-tic limit
        picture, points, died, out_of_time, _ = game.step(0)
        total += points
        if died or out_of_time:
            break
    assert out_of_time and not died
    assert total == -300  # this level takes 1 point for every tic
    assert picture.any(), "the last picture is Doom's blank end screen"
    game.close()


def test_medkits_earn_points():
    game = SOLO_GAMES["doom-health"]()
    game.reset(seed=0)
    player, extra = game.unwrapped.game, 0
    for step in range(500):
        before = player.get_game_variable(vzd.GameVariable.HEALTH)
        _, points, died, out_of_time, _ = game.step(np.array([1, 0, step % 4 == 0, 0]))  # walk and turn a little
        if died or out_of_time:
            game.reset()
            continue
        gained = player.get_game_variable(vzd.GameVariable.HEALTH) - before
        assert points == pytest.approx(4 + max(0, gained))  # 1 point for each of the 4 tics, and the medkit
        extra += points - 4
    assert extra > 0, "the player never found a medkit"
    game.close()


def test_only_fired_bullets_cost_points():
    game = SOLO_GAMES["doom-defend"]()
    game.reset(seed=0)
    player = game.unwrapped.game
    for _ in range(8):
        before = player.get_game_variable(vzd.GameVariable.AMMO2)
        _, points, *_ = game.step(1)  # shoot
        fired = before - player.get_game_variable(vzd.GameVariable.AMMO2)
        assert points + fired / 4 in (0, 1), "a hit is worth 1 point"
    assert player.get_game_variable(vzd.GameVariable.AMMO2) < 26
    died = False
    while not died:
        _, points, died, *_ = game.step(0)
    assert points == -1, "the bullets that are left must not cost anything"
    game.close()


def test_pokemon_file_missing(tmp_path):
    with pytest.raises(SystemExit, match="your own copy.*PokemonRed.gb"):
        PokemonRed(rom=tmp_path / "PokemonRed.gb")


def test_pokemon_file_missing_in_training(tmp_path, monkeypatch):
    # An error inside a copy would only say "connection reset".
    monkeypatch.setattr(pokemon, "ROM", tmp_path / "PokemonRed.gb")
    with pytest.raises(SystemExit, match="your own copy.*PokemonRed.gb"):
        open_games("pokemon", copies=2).close()


def test_pokemon_wrong_file(tmp_path):
    wrong = tmp_path / "PokemonRed.gb"
    wrong.write_bytes(b"not the game")
    with pytest.raises(SystemExit, match="not the Pokemon Red version"):
        PokemonRed(rom=wrong)


def strengthen(memory):
    """Give the first Pokemon 999 of everything, so that it wins every fight."""
    if memory[0xD163]:  # how many Pokemon the agent has
        memory[0xD16C:0xD16E] = [3, 0xE7]  # health: 999 is 3 * 256 + 0xE7
        memory[0xD18D:0xD197] = [3, 0xE7] * 5  # full health, attack, defence, speed and special
        memory[0xD188:0xD18C] = [35] * 4  # how often it can still use each attack


def walk(game, arrived):
    """A scripted player who takes the shortest way until it has arrived. If it is stuck for two steps, because of a
    text or because somebody is in the way, it tries something else. Returns the points it got."""
    place, stuck, total = None, 0, 0
    for _ in range(4000):
        strengthen(game.memory)
        before = place
        place = game.memory[pokemon.MAP], game.memory[pokemon.X], game.memory[pokemon.Y]
        stuck = stuck + 1 if place == before else 0
        _, x, y = place
        distances = pokemon.walking_distances(game.memory, game._target())
        next_to = {"down": (x, y + 1), "up": (x, y - 1), "left": (x - 1, y), "right": (x + 1, y)}
        closer = [button for button, spot in next_to.items() if distances.get(spot, 999) < distances.get((x, y), 0)]
        if game.memory[pokemon.FIGHT] or not closer:
            button = "a"
        elif stuck < 2:
            button = closer[0]
        else:
            button = random.choice([*closer, "a", "a", "b"])
        _, points, *_ = game.step(game.BUTTONS.index(button))
        assert 0 <= points < 2, "one checkpoint at a time: going into a Pokemon Center is not healing"
        total += points
        if arrived():
            return total
    pytest.fail(f"lost at {place}, checkpoint {game.reached}")


@needs_pokemon
def test_pokemon_way_to_the_first_badge():
    """The shortest way from checkpoint to checkpoint leads to the badge, if the first Pokemon wins every fight."""
    random.seed(0)
    game = PokemonRed()
    game.reset()
    assert game.memory[pokemon.OPTIONS] == 0b10000001, "fast text and no animations in fights"
    points = walk(game, lambda: game.reached == len(pokemon.CHECKPOINTS))
    assert points > 90, "31 for the checkpoints, more than 60 for getting closer, and the fights"
    game.close()


@needs_pokemon
def test_pokemon_centers():
    """The agent has to heal in both on its way, and does not come back to them on its own."""
    game = PokemonRed()
    game.reset()
    for reached, center, city, target in ((18, pokemon.VIRIDIAN_CENTER, pokemon.VIRIDIAN_CITY, (18, -1)),
                                          (27, pokemon.PEWTER_CENTER, pokemon.PEWTER_CITY, (16, 17))):
        game.reached = reached
        game.memory[pokemon.MAP] = center
        assert game._target() == (3, 2), "to the nurse"
        assert not game._reached_next()
        game.memory[pokemon.LAST_CENTER] = city
        assert game._reached_next(), "healed"
        game.reached += 1
        assert game._target() == (3, 8), "out of the door"
        game.reached += 1
        game.memory[pokemon.MAP] = city
        assert game._target() == target, "on with the way"
    game.close()


@needs_pokemon
def test_pokemon_route_2_has_two_parts():
    """Only the forest connects them. After a lost fight behind it, the agent comes to the southern one again."""
    game = PokemonRed()
    game.reset()
    game.memory[pokemon.MAP] = pokemon.ROUTE_2
    for row, target, is_new in ((71, (3, 43), False), (11, (8, -1), True)):
        game.memory[pokemon.Y] = row
        game.reached = 30  # on the way back to Brock
        assert game._target() == target
        game.reached = 24  # just out of the forest
        assert game._reached_next() == is_new, "only the northern part is the next checkpoint"
    game.close()


@needs_pokemon
def test_pokemon_way_out_of_a_wrong_house(monkeypatch):
    game = PokemonRed()
    game.reset()
    memory, blues_house = game.memory, 39
    walk(game, lambda: memory[pokemon.MAP] == pokemon.PALLET_TOWN)
    monkeypatch.setattr(game, "_target", lambda: (13, 5))  # the door of the house next door
    walk(game, lambda: memory[pokemon.MAP] == blues_house)
    monkeypatch.undo()
    assert game._target() == (memory[pokemon.X], memory[pokemon.Y] + 1), "back out through the door"
    walk(game, lambda: memory[pokemon.MAP] == pokemon.PALLET_TOWN)
    assert game._target() == (10, -1), "north, as before"
    game.close()


@needs_pokemon
def test_pokemon_way_back_from_a_wrong_road():
    """Route 22 leads to a gate house. Whoever comes out of that has to go back to where they first came from."""
    game = PokemonRed()
    game.reset()

    def arrive(number, column, row, facing):
        game.memory[pokemon.MAP], game.memory[pokemon.X], game.memory[pokemon.Y] = number, column, row
        game.memory[pokemon.FACING] = facing
        game._remember_way_out()
        return game._target()

    route_22, gate_house, down, up, left = 33, 193, 0, 4, 8
    assert arrive(route_22, 39, 9, left) == (40, 9)
    assert arrive(gate_house, 4, 7, up) == (4, 8)
    assert arrive(route_22, 8, 6, down) == (40, 9)
    game.close()


@needs_pokemon
def test_pokemon_walking_distances():
    """The agent starts at column 3 and row 6, right below a games console."""
    game = PokemonRed()
    game.reset()
    to_the_stairs = pokemon.walking_distances(game.memory, (7, 1))
    assert [to_the_stairs[spot] for spot in [(7, 1), (6, 1), (7, 2), (3, 6)]] == [0, 1, 1, 9]
    assert (3, 5) not in to_the_stairs and (8, 1) not in to_the_stairs
    behind_the_edge = pokemon.walking_distances(game.memory, (3, 8))
    assert behind_the_edge[3, 7] == 1 and behind_the_edge[3, 6] == 2
    game.close()


@needs_pokemon
def test_pokemon_points():
    game = PokemonRed()

    def points(*buttons):
        return [game.step(game.BUTTONS.index(button))[1] for button in buttons]

    for _ in range(2):  # every try earns them again
        game.reset()
        assert points("right", "left", "right", "right") == pytest.approx([0.1, 0, 0, 0.1]), "never twice"
    game.reached = 1  # now the next checkpoint is downstairs
    assert points("up", "up") == [0, 0], "only on the map of the next checkpoint"
    game.close()


@needs_pokemon
def test_pokemon_points_for_hits():
    """The other Pokemon has 20 health. FIGHT is 1 for a wild one, 2 for a trainer's and 0 without a fight."""
    game = PokemonRed()
    game.reset()

    def points(fight, health):
        game.memory[pokemon.FIGHT] = fight
        game.memory[pokemon.HEALTH + 1] = health
        game.memory[pokemon.FULL_HEALTH + 1] = 20
        return game.step(game.BUTTONS.index("b"))[1]

    assert [points(1, health) for health in (20, 15, 15, 0)] == pytest.approx([0, 0.25, 0, 0.75])
    assert [points(2, health) for health in (20, 10)] == pytest.approx([0, 0.5]), "a trainer sends out another one"
    assert [points(0, 10), points(1, 20), points(0, 20)] == [0, 0, 0], "nothing for running away"
    assert game.waiting == 9, "in training, hits do not make a try longer"
    game.close()


@needs_pokemon
def test_pokemon_marker(monkeypatch):
    """The agent sees where to go: a black square with a white centre, at the edge if it's too far away."""
    game = PokemonRed()
    game.reset()  # to column 3 and row 6
    marker = np.zeros((8, 8, 1), np.uint8)
    marker[2:6, 2:6] = 255
    for target, (left, top) in {(4, 6): (42, 35), (3, 4): (34, 16), (30, 6): (76, 35), (-9, 30): (0, 76)}.items():
        monkeypatch.setattr(game, "_target", lambda target=target: target)
        picture, *_ = game.step(game.BUTTONS.index("b"))
        expected = shrink(game.render())
        expected[top : top + 8, left : left + 8] = marker
        assert (picture == expected).all(), target
    game.memory[pokemon.FIGHT] = 1
    assert (game._picture() == shrink(game.render())).all(), "no marker in a fight"
    game.close()


@needs_pokemon
def test_pokemon_saved_games(tmp_path, monkeypatch):
    """Two copies in the same training, with three checkpoints that are only story events."""
    monkeypatch.setattr(pokemon, "CHECKPOINTS", [(pokemon.BEDROOM, 7, 1, pokemon.event(n)) for n in (0, 1, 2)])
    saves = tmp_path / "saves"
    game, other = PokemonRed(saves=saves), PokemonRed(saves=saves)
    wait = game.BUTTONS.index("b")

    def begin(*chances):
        """The checkpoint where the other copy starts if random.random() returns these numbers."""
        dice = iter(chances)
        monkeypatch.setattr(pokemon.random, "random", lambda: next(dice))
        other.reset()
        assert other.memory[pokemon.STORY_EVENTS] == 2**other.reached - 1, "all events up to there have happened"
        _, points, *_ = other.step(wait)
        assert points == 0, "it only earns what is new since the save"
        return other.reached

    def reach_next(copy):
        copy.memory[pokemon.STORY_EVENTS] += 2**copy.reached
        _, points, badge, *_ = copy.step(wait)
        return points, badge

    assert begin() == 0, "nothing is saved yet"
    game.reset()
    assert [reach_next(game) for _ in range(3)] == [(1, False), (1, False), (1, True)], "the last one ends the game"
    assert sorted(file.name for file in saves.iterdir()) == ["1.state", "2.state"]
    new_game, go_on, furthest, practice = 0.4, 0.6, 0.4, 0.6
    assert [begin(new_game), begin(go_on, furthest), begin(go_on, practice)] == [0, 2, 1]
    for number in (1, 2):
        os.utime(saves / f"{number}.state", (0, 0))
    other.step(other.BUTTONS.index("right"))  # closer to the next checkpoint
    reach_next(other)
    assert (saves / "2.state").stat().st_mtime > 0, "the latest save replaces the one before"
    assert (saves / "1.state").stat().st_mtime == 0, "but it only saves when it reaches a checkpoint"
    game.close()
    other.close()


@needs_pokemon
def test_pokemon_practises_what_is_hard(tmp_path, monkeypatch):
    """The longer ago the next checkpoint was reached, the more tries begin right before it."""
    game = PokemonRed(saves=tmp_path)
    for number, seconds in enumerate((5, 10, 5, 1000, 3000), start=6):  # up to 10
        save = tmp_path / f"{number}.state"
        save.touch()
        os.utime(save, (time.time() - seconds,) * 2)
    monkeypatch.setattr(pokemon.random, "random", lambda: 0.6)  # neither a new game nor the furthest checkpoint
    picked = [int(game._pick_save().stem) for _ in range(2000)]
    assert picked.count(9) > 1300 and picked.count(8) > 300
    assert picked.count(6) + picked.count(7) < 100 and picked.count(10) == 0
    game.close()


@needs_pokemon
def test_pokemon_tries_in_training(tmp_path, monkeypatch):
    """In training, a try goes on for as long as the agent gets further. Everywhere else, it has a fixed length."""
    monkeypatch.setattr(pokemon, "PATIENCE", 5)
    monkeypatch.setattr(pokemon, "FULL_TRY", 6)
    monkeypatch.setattr(PokemonRed, "_pick_save", lambda self: None)  # always a new game
    nothing, closer, checkpoint = "bbbbbbbb", "bbrlrbbb", "bb!bbbbb"  # only the first "r" is closer than ever before
    for saves, moves, last in (
        (tmp_path, nothing, 5), (tmp_path, closer, 8), (tmp_path, checkpoint, 8), (None, nothing, 6), (None, closer, 6)
    ):
        game = pokemon.make(saves)
        for _ in range(2):
            game.reset()
            for step, move in enumerate(moves[:last], start=1):
                if move == "!":
                    game.unwrapped.memory[pokemon.MAP] = pokemon.HOME
                button = {"l": "left", "r": "right"}.get(move, "b")
                _, _, died, out_of_time, _ = game.step(game.unwrapped.BUTTONS.index(button))
                assert (died, out_of_time) == (False, step == last), "running out of time is not death"
        game.close()


@needs_pokemon
def test_pokemon_saves_only_in_training(tmp_path):
    for saves in (tmp_path, None):
        games = open_games("pokemon", copies=1, saves=saves)
        assert games.get_attr("saves") == [saves]
        games.close()


@needs_pokemon
def test_pokemon_leaves_no_files():
    before = set(ROM.parent.iterdir())
    game = PokemonRed()
    game.reset()
    game.close()
    assert set(ROM.parent.iterdir()) == before


@pytest.mark.skipif(not (ROOT / ".git").exists(), reason="this copy of the project came without git")
def test_git_never_tracks_game_files():
    git = partial(subprocess.run, cwd=ROOT, capture_output=True, text=True)
    tracked = git(["git", "ls-files"]).stdout.splitlines()
    assert {Path(file).suffix for file in tracked} == {"", ".py", ".md", ".txt", ".gif", ".png", ".zip"}
    agents = [file for file in tracked if file.endswith(".zip")]
    assert agents == sorted(f"agents/{game}/agent.zip" for game in ALL_GAMES)
    never = ["roms/anything.txt", "copy.gb", "COPY.GB", "Game (USA).zip", "DOOM2.WAD", "vizdoom-crash.log",
             "runs/pong/scale.pkl", "agents/pong/1000-steps.gif", "agents/doom-crew-talk/words.png"]
    assert git(["git", "check-ignore", *never]).stdout.splitlines() == never
