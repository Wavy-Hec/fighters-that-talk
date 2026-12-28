"""The solo games: what the agent sees, what earns points, and when a try ends."""
import subprocess
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import vizdoom as vzd
from gymnasium.wrappers import TimeLimit

from games import SOLO_GAMES, open_games, pokemon
from games.pokemon import ROM, PokemonRed

ROOT = Path(__file__).parent.parent
needs_pokemon = pytest.mark.skipif(not ROM.exists(), reason="needs your own copy of Pokemon Red")


@pytest.mark.parametrize("name", sorted(SOLO_GAMES))
def test_solo_game(name):
    if name == "pokemon" and not ROM.exists():
        pytest.skip("needs your own copy of Pokemon Red")
    game = SOLO_GAMES[name]()
    picture, _ = game.reset(seed=0)
    for button in (0, game.action_space.n - 1, 0):
        assert picture.shape == (84, 84, 1)
        assert picture.dtype == np.uint8
        picture, points, _, _, _ = game.step(button)
        assert np.isfinite(points)
    assert game.render().ndim == 3, "GIFs need the full colour screen"
    game.close()


def test_doom_levels():
    calm, crowded = SOLO_GAMES["doom-basic"](), SOLO_GAMES["doom-deathmatch"]()
    assert calm.action_space.n == 4  # nothing, left, right, shoot
    assert crowded.action_space.n > 10
    calm.close()
    crowded.close()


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
        _, points, died, out_of_time, _ = game.step((3, 3, 3, 1)[step % 4])  # walk forward and turn a little
        if died or out_of_time:
            game.reset()
            continue
        gained = player.get_game_variable(vzd.GameVariable.HEALTH) - before
        assert points == pytest.approx(4 + max(0, gained))  # 1 point for each of the 4 tics, and the medkit
        extra += points - 4
    assert extra > 0, "the player never found a medkit"
    game.close()


def test_pokemon_file_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="your own copy.*PokemonRed.gb"):
        PokemonRed(rom=tmp_path / "PokemonRed.gb")


def test_pokemon_file_missing_in_training(tmp_path, monkeypatch):
    # An error inside a copy would only say "connection reset".
    monkeypatch.setattr(pokemon, "ROM", tmp_path / "PokemonRed.gb")
    with pytest.raises(FileNotFoundError, match="your own copy.*PokemonRed.gb"):
        open_games("pokemon", copies=2).close()


def test_pokemon_wrong_file(tmp_path):
    wrong = tmp_path / "PokemonRed.gb"
    wrong.write_bytes(b"not the game")
    with pytest.raises(ValueError, match="not the Pokemon Red version"):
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
    included = ("boxing-1v1", "doom-2v2-ping", "doom-2v2-talk", "doom-2v2", "pong-1v1")
    assert agents == [f"agents/{game}/agent.zip" for game in included]
    never = ["roms/anything.txt", "copy.gb", "COPY.GB", "Game (USA).zip", "DOOM2.WAD", "vizdoom-crash.log"]
    assert git(["git", "check-ignore", *never]).stdout.splitlines() == never
