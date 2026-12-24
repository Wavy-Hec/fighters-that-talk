"""Every game must fit the one shared trainer: same picture size, sane rewards."""
import subprocess
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from games import SOLO_GAMES, open_games, pokemon
from games.pokemon import ROM, PokemonRed

ROOT = Path(__file__).parent.parent
needs_pokemon = pytest.mark.skipif(not ROM.exists(), reason="needs your own copy of Pokemon Red")


@pytest.mark.parametrize("name", sorted(SOLO_GAMES))
def test_every_game_shows_the_agent_an_84x84_grey_picture(name):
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


def test_the_game_name_picks_the_right_doom_level():
    calm, crowded = SOLO_GAMES["doom-basic"](), SOLO_GAMES["doom-deathmatch"]()
    assert calm.action_space.n == 4  # nothing, left, right, shoot
    assert crowded.action_space.n > 10
    calm.close(), crowded.close()


def test_running_out_of_time_in_doom_is_not_treated_as_dying():
    # Otherwise the agent learns that surviving to the end is as bad as being killed.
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


def test_pokemon_without_the_game_file_says_where_to_put_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="your own copy.*PokemonRed.gb"):
        PokemonRed(rom=tmp_path / "PokemonRed.gb")


def test_training_without_the_game_file_gives_the_same_clear_message(tmp_path, monkeypatch):
    # Copies of a game run in separate processes, where an error would surface as "connection reset".
    monkeypatch.setattr(pokemon, "ROM", tmp_path / "PokemonRed.gb")
    with pytest.raises(FileNotFoundError, match="your own copy.*PokemonRed.gb"):
        open_games("pokemon", copies=2).close()


def test_pokemon_rejects_a_different_game_file(tmp_path):
    wrong = tmp_path / "PokemonRed.gb"
    wrong.write_bytes(b"not the game")
    with pytest.raises(ValueError, match="not the Pokemon Red version"):
        PokemonRed(rom=wrong)


@needs_pokemon
def test_pokemon_pays_for_new_ground_but_not_for_walking_back():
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
def test_pokemon_forgets_old_ground_when_a_new_try_starts():
    game = PokemonRed()
    right = game.BUTTONS.index("right")
    game.reset()
    _, first_try, *_ = game.step(right)
    game.reset()
    _, second_try, *_ = game.step(right)
    assert second_try == first_try > 0
    game.close()


@needs_pokemon
@pytest.mark.parametrize("where, worth", [(0xD18C, 1), (0xD747, 2), (0xD356, 10)], ids=["level", "story event", "badge"])
def test_pokemon_pays_for_levels_story_events_and_badges(where, worth):
    game = PokemonRed()
    game.reset()
    game.game.memory[where] += 1
    _, points, *_ = game.step(game.BUTTONS.index("b"))
    assert points == pytest.approx(worth)
    game.close()


@needs_pokemon
def test_running_out_of_time_in_pokemon_is_not_treated_as_dying():
    game = PokemonRed(max_steps=2)
    game.reset()
    assert [game.step(0)[2:4] for _ in range(2)] == [(False, False), (False, True)]  # (died, out of time)
    game.close()


@needs_pokemon
def test_pokemon_leaves_no_files_next_to_the_game():
    before = set(ROM.parent.iterdir())
    game = PokemonRed()
    game.reset()
    game.close()
    assert set(ROM.parent.iterdir()) == before


def test_git_never_tracks_game_files():
    git = partial(subprocess.run, cwd=ROOT, capture_output=True, text=True)
    tracked = git(["git", "ls-files"]).stdout.splitlines()
    assert {Path(file).suffix for file in tracked} == {"", ".py", ".md", ".txt", ".gif", ".html", ".json"}
    never = ["roms/anything.txt", "copy.gb", "COPY.GB", "Game (USA).zip", "DOOM2.WAD", "vizdoom-crash.log"]
    assert git(["git", "check-ignore", *never]).stdout.splitlines() == never
