"""The 2v2 Doom arena, drawn as text. Change the drawing to change the arena.

    #  wall        .  floor        S  a place where players appear, facing the middle
"""
import math
import struct

import cv2
import numpy as np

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
WALL, FLOOR, WHITE, YELLOW = (110, 90, 60), (45, 45, 45), (255, 255, 255), (255, 210, 0)  # colours in films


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


def seen_from_above(drawing, width, players, pings=()):
    """A picture of the arena for the films. Every player is a dot, and lights up what they can see.

    players: (x, y, facing), a colour and a word for each. pings: from where to where."""
    rows = drawing.strip().splitlines()
    scale = width / len(rows[0]) / SQUARE  # pixels for one step of 1 on the map
    height = round(len(rows) * SQUARE * scale)
    wall = np.array([[square == "#" for square in row] for row in rows], np.uint8)
    wall = cv2.resize(wall, (width, height), interpolation=cv2.INTER_NEAREST) > 0

    def pixel(x, y):  # on the map y goes up, in a picture down
        spots = np.stack([x * scale, height - y * scale], axis=-1)
        return spots.astype(int).clip(0, (width - 1, height - 1))

    picture = np.full((height, width, 3), FLOOR, np.uint8)
    for (x, y, facing), colour, _ in players:
        rays = np.radians(facing + np.linspace(-45, 45, 91))[:, None]
        away = np.arange(0, SQUARE * (len(rows) + len(rows[0])), SQUARE / 10)  # further than any arena
        path = pixel(x + away * np.cos(rays), y + away * np.sin(rays))
        ends = wall[path[..., 1], path[..., 0]]
        ends[:, -1] = True
        edge = path[np.arange(len(path)), ends.argmax(axis=1)]
        lit = cv2.fillPoly(picture.copy(), [np.vstack([pixel(x, y), edge])], colour)
        picture = cv2.addWeighted(picture, 0.75, lit, 0.25, 0)
    picture[wall] = WALL
    for start, end in pings:
        start, end = pixel(*start), pixel(*end)
        length = np.linalg.norm(end - start)
        if length > 9:  # otherwise the two dots touch
            tip = end - (end - start) * 9 / length  # next to the dot, not under it
            cv2.arrowedLine(picture, start.tolist(), tip.astype(int).tolist(), YELLOW, 2, tipLength=8 / length)
    for (x, y, _), colour, word in players:
        dot = pixel(x, y).tolist()
        cv2.circle(picture, dot, width // 45, colour, -1)
        cv2.circle(picture, dot, width // 45, WHITE, 1)
        beside = dot[0] + 9, dot[1] + (20 if dot[1] < 40 else -7)  # not on the top wall, where the points are
        cv2.putText(picture, word, beside, cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
    return picture
