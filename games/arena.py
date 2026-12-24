"""The 2v2 Doom arena, drawn as text. Change the drawing and you change the battlefield.

    #  wall        .  floor        S  a place where players appear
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

    corners, walls, sides, spawns = {}, [], [], []
    for r, row in enumerate(rows):
        for c, square in enumerate(row):
            if square == "#":
                continue
            left, right = c * SQUARE, (c + 1) * SQUARE
            bottom, top = (height - 1 - r) * SQUARE, (height - r) * SQUARE
            if square == "S":
                x, y = (left + right) / 2, (bottom + top) / 2
                facing = round(math.degrees(math.atan2(height * SQUARE / 2 - y, width * SQUARE / 2 - x))) % 360
                spawns.append((x, y, facing))
            # Doom walls have a front: walking from the first corner to the second, it is on your right.
            for wall_r, wall_c, start, end in (
                (r - 1, c, (left, top), (right, top)),
                (r + 1, c, (right, bottom), (left, bottom)),
                (r, c - 1, (left, bottom), (left, top)),
                (r, c + 1, (right, top), (right, bottom)),
            ):
                if rows[wall_r][wall_c] == "#":
                    walls.append([corners.setdefault(corner, len(corners)) for corner in (start, end)])
                    outside = wall_r in (0, height - 1) or wall_c in (0, width - 1)
                    # Crates in the middle, and a different wall on each half so players can tell where they are.
                    sides.append("CRATE1" if not outside else "WOOD5" if c < width / 2 else "MFLR8_1")

    use = "skill1 = true; skill2 = true; skill3 = true; skill4 = true; skill5 = true; dm = true; single = true;"
    text = ['namespace = "zdoom";']
    text += [f"thing {{ x = {x}; y = {y}; type = 11; angle = {facing}; {use} }}" for x, y, facing in spawns]
    text += [f"thing {{ x = {x}; y = {y}; type = 1; angle = {facing}; {use} }}" for x, y, facing in spawns[:1]]
    text += [f"vertex {{ x = {x}; y = {y}; }}" for x, y in corners]
    text += [f"linedef {{ v1 = {a}; v2 = {b}; sidefront = {n}; blocking = true; }}" for n, (a, b) in enumerate(walls)]
    text += [f'sidedef {{ sector = 0; texturemiddle = "{texture}"; }}' for texture in sides]
    text += ['sector { heightceiling = 128; texturefloor = "FLOOR0_3"; textureceiling = "CEIL4_1"; lightlevel = 220; }']

    # A Doom map file is a header, the contents, and then a list of what is where.
    parts, contents, listing = {"MAP01": b"", "TEXTMAP": "\n".join(text).encode(), "ENDMAP": b""}, b"", b""
    for name, part in parts.items():
        listing += struct.pack("<ii8s", 12 + len(contents), len(part), name.encode())
        contents += part
    path.write_bytes(b"PWAD" + struct.pack("<ii", len(parts), 12 + len(contents)) + contents + listing)
    return path
