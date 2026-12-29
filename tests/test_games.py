"""The solo games: what the agent sees, what earns points, and when a try ends."""
import subprocess
from functools import partial
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import vizdoom as vzd
from gymnasium.wrappers import TimeLimit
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


@needs_pokemon
def test_pokemon_pays_for_new_tiles_only():
    game = PokemonRed()
    game.reset()
    right, left = game.BUTTONS.index("right"), game.BUTTONS.index("left")
    _, first_step, *_ = game.step(right)
    _, walking_back, *_ = game.step(left)
    _, same_step_again, *_ = game.step(right)
    assert first_step > 0
    assert walking_back == 0
    assert same_step_again == 0
    game.close()


@needs_pokemon
def test_pokemon_tiles_are_new_again_after_reset():
    game = PokemonRed()
    right = game.BUTTONS.index("right")
    game.reset()
    _, first_try, *_ = game.step(right)
    game.reset()
    _, second_try, *_ = game.step(right)
    assert second_try == first_try > 0
    game.close()


@needs_pokemon
@pytest.mark.parametrize(
    "where, worth", [(0xD18C, 1), (0xD747, 2), (0xD356, 10)], ids=["level", "story event", "badge"]
)
def test_pokemon_points(where, worth):
    game = PokemonRed()
    game.reset()
    game.game.memory[where] += 1
    _, points, *_ = game.step(game.BUTTONS.index("b"))
    assert points == pytest.approx(worth)
    game.close()


@needs_pokemon
def test_pokemon_time_limit_is_not_death():
    game = TimeLimit(PokemonRed(), 2)
    game.reset()
    assert [game.step(0)[2:4] for _ in range(2)] == [(False, False), (False, True)]  # (died, out of time)
    game.close()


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
