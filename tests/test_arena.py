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


def test_a_tiny_room_gets_walls_all_around_and_spawn_points_in_the_middle_of_their_squares(tmp_path):
    text = map_text(build_arena("######\n#SSSS#\n######", tmp_path / "tiny.wad"))
    assert len(re.findall(r"\blinedef\b", text)) == 4 + 4 + 1 + 1
    # One square is 96 units, so the middle of the second square is at 144.
    spawns = re.findall(r"x = ([\d.]+); y = ([\d.]+); type = 11;", text)
    assert spawns == [("144.0", "144.0"), ("240.0", "144.0"), ("336.0", "144.0"), ("432.0", "144.0")]


def test_a_pillar_adds_walls_on_all_its_sides(tmp_path):
    room = "#####\n#SSS#\n#S#.#\n#...#\n#####"
    text = map_text(build_arena(room, tmp_path / "pillar.wad"))
    assert len(re.findall(r"\blinedef\b", text)) == 12 + 4  # 3 squares along each side, plus the pillar


@pytest.mark.parametrize(
    "broken, why",
    [
        ("######\n#SSSS\n######", "equally long"),
        ("SSSS\n....\n....", "wall all the way around"),
        ("#####\n#SSS#\n#####", "four S"),  # two players would keep landing on each other, and no match could start
    ],
)
def test_a_broken_drawing_is_refused(broken, why, tmp_path):
    with pytest.raises(ValueError, match=why):
        build_arena(broken, tmp_path / "broken.wad")
