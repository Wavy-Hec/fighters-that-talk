"""The 2v2 Doom arena, drawn as text. Change the drawing to change the arena.

    #  wall        .  floor        S  a place where players appear, facing the middle
"""
import math
import struct

ARENA = """
################
#S....S..S....S#
#..............#
#..##..##..##..#
#..#...##...#..#
#......##......#
#......##......#
#..#...##...#..#
#..##..##..##..#
#..............#
#S....S..S....S#
################
"""
SQUARE = 96  # the size of one character on the map; a player is 32 wide


def build_arena(drawing, path):
    """Turn a drawing into a Doom map file."""
    rows = drawing.strip().splitlines()
    height, width = len(rows), len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("every row of the arena must be equally long")
    if set(rows[0] + rows[-1] + "".join(row[0] + row[-1] for row in rows)) != {"#"}:
        raise ValueError("the arena needs a wall all the way around")
    if drawing.count("S") < 4:
        raise ValueError("the arena needs at least four S, one place for each player to appear")

    walls, spawns = [], []
    for r, row in enumerate(rows):
        for c, square in enumerate(row):
            if square == "#":
                continue
            left, right = c * SQUARE, (c + 1) * SQUARE
            bottom, top = (height - 1 - r) * SQUARE, (height - r) * SQUARE
            if square == "S":
                x, y = (left + right) / 2, (bottom + top) / 2
                to_the_middle = math.atan2(height * SQUARE / 2 - y, width * SQUARE / 2 - x)
                spawns.append((x, y, round(math.degrees(to_the_middle)) % 360))
            # Doom walls have a front: walking from the first corner to the second, it is on your right.
            for wall_r, wall_c, start, end in (
                (r - 1, c, (left, top), (right, top)),
                (r + 1, c, (right, bottom), (left, bottom)),
                (r, c - 1, (left, bottom), (left, top)),
                (r, c + 1, (right, top), (right, bottom)),
            ):
                if rows[wall_r][wall_c] == "#":
                    # Crates in the middle, and a different wall on each half so players can tell where they are.
                    texture = "CRATE1"
                    if wall_r in (0, height - 1) or wall_c in (0, width - 1):
                        texture = "WOOD5" if c < width / 2 else "MFLR8_1"
                    walls.append((start, end, texture))
    path.write_bytes(map_file(walls, spawns))
    return path


def map_file(walls, spawns):
    """The walls and the places where players appear, written the way Doom wants them."""
    text = ['namespace = "zdoom";']
    for x, y, facing in spawns:  # type 11 is a place for players in a match
        text.append(f"thing {{ x = {x}; y = {y}; type = 11; angle = {facing}; skill3 = true; dm = true; }}")
    for n, (start, end, texture) in enumerate(walls):  # wall n goes from corner 2n to corner 2n + 1
        text += [f"vertex {{ x = {x}; y = {y}; }}" for x, y in (start, end)]
        text.append(f"linedef {{ v1 = {2 * n}; v2 = {2 * n + 1}; sidefront = {n}; blocking = true; }}")
        text.append(f'sidedef {{ sector = 0; texturemiddle = "{texture}"; }}')
    text.append(
        'sector { heightceiling = 128; texturefloor = "FLOOR0_3"; textureceiling = "CEIL4_1"; lightlevel = 220; }'
    )

    # The file is a header of 12 bytes, the contents, and then a list of what is where.
    contents, listing = b"", b""
    for name, part in (("MAP01", ""), ("TEXTMAP", "\n".join(text)), ("ENDMAP", "")):
        listing += struct.pack("<ii8s", 12 + len(contents), len(part), name.encode())
        contents += part.encode()
    return b"PWAD" + struct.pack("<ii", 3, 12 + len(contents)) + contents + listing
