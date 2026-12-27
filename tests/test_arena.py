"""The Doom arena is drawn as text and turned into a real Doom map, and into a picture for the films."""
import re
import struct

import pytest

from games.arena import FLOOR, SQUARE, WALL, build_arena, seen_from_above


def map_text(wad):
    data = wad.read_bytes()
    count, directory = struct.unpack("<ii", data[4:12])
    for n in range(count):
        start, size, name = struct.unpack("<ii8s", data[directory + 16 * n : directory + 16 * (n + 1)])
        if name.rstrip(b"\0") == b"TEXTMAP":
            return data[start : start + size].decode()


def test_walls_and_spawn_points(tmp_path):
    text = map_text(build_arena("######\n#SSSS#\n######", tmp_path / "tiny.wad"))
    assert len(re.findall(r"\blinedef\b", text)) == 4 + 4 + 1 + 1
    # One square is 96 units, so the middle of the second square is at 144.
    spawns = re.findall(r"x = ([\d.]+); y = ([\d.]+); type = 11;", text)
    assert spawns == [("144.0", "144.0"), ("240.0", "144.0"), ("336.0", "144.0"), ("432.0", "144.0")]


def test_pillar(tmp_path):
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
def test_broken_drawing(broken, why, tmp_path):
    with pytest.raises(ValueError, match=why):
        build_arena(broken, tmp_path / "broken.wad")


ROOM = """
########
#......#
#..##..#
#......#
########
"""


def test_seen_from_above():
    red, blue = (200, 0, 0), (0, 0, 200)
    west = (1.5 * SQUARE, 2.5 * SQUARE, 0)  # in the middle row, on the left of the pillar and looking at it
    south = (5.5 * SQUARE, 1.5 * SQUARE, 270)  # on the right, looking down
    picture = seen_from_above(ROOM, 400, [(west, red, ""), (south, blue, "")])
    assert picture.shape == (250, 400, 3)  # 8 squares by 5, so one square is 50 pixels

    def at(column, row):
        return tuple(picture[int(row * 50), int(column * 50)])

    assert at(0.5, 0.5) == at(3.5, 2.5) == WALL
    assert at(1.5, 2.5) == red and at(5.5, 3.5) == blue
    assert at(2.5, 2.5) != FLOOR and at(2.5, 2.5)[0] > at(2.5, 2.5)[2], "red light in front of the red player"
    assert at(5.5, 2.5) == at(1.1, 2.5) == FLOOR, "no light behind anybody"
    assert at(5.2, 2.5) == FLOOR, "no light behind the pillar"


@pytest.mark.parametrize("columns", [7, 16, 23])
def test_any_arena_is_as_wide_as_the_film(columns):
    drawing = "\n".join(["#" * columns, "#" + "." * (columns - 2) + "#", "#" * columns])
    player = (1.5 * SQUARE, 1.5 * SQUARE, 0), (200, 0, 0), "7"
    touching = [((1.5 * SQUARE, 1.5 * SQUARE), (1.5 * SQUARE + away, 1.5 * SQUARE)) for away in range(0, 100, 5)]
    assert seen_from_above(drawing, 320, [player], touching).shape == (round(320 * 3 / columns), 320, 3)
