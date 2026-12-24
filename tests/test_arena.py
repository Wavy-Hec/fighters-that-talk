"""The Doom arena is drawn as text and turned into a real Doom map."""
import re
import struct

import pytest

from games.arena import build_arena


def map_text(wad):
    data = wad.read_bytes()
    count, directory = struct.unpack("<ii", data[4:12])
    for n in range(count):
        start, size, name = struct.unpack("<ii8s", data[directory + 16 * n : directory + 16 * (n + 1)])
        if name.rstrip(b"\0") == b"TEXTMAP":
            return data[start : start + size].decode()


def test_a_one_square_room_gets_four_walls_and_one_spawn_point_in_the_middle(tmp_path):
    text = map_text(build_arena("###\n#S#\n###", tmp_path / "tiny.wad"))
    assert len(re.findall(r"\blinedef\b", text)) == 4
    # One square is 96 units, so the middle of the second square is at 144.
    assert re.findall(r"x = ([\d.]+); y = ([\d.]+); type = 11;", text) == [("144.0", "144.0")]


def test_a_pillar_adds_walls_on_all_its_sides(tmp_path):
    room = "#####\n#S..#\n#.#.#\n#...#\n#####"
    text = map_text(build_arena(room, tmp_path / "pillar.wad"))
    assert len(re.findall(r"\blinedef\b", text)) == 12 + 4  # 3 squares along each side, plus the pillar


@pytest.mark.parametrize("broken", ["###\n#.\n###", "S..\n...\n...", "###\n#.#\n###"])
def test_a_broken_drawing_is_refused(broken, tmp_path):
    with pytest.raises(ValueError):  # uneven rows, a missing outer wall, nowhere to spawn
        build_arena(broken, tmp_path / "broken.wad")
