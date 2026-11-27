"""Writing machine parts that do not depend on the notebook size (draft, 2026-11-27).

CoreXY on 8 mm rods with LM8UU bearings, GT2 6 mm belts, NEMA 17 motors, an SG90 pen lift.
Units are mm. Z points up. The X rods run along X; the Y rods run along Y.

Run: uv run --no-project --python 3.12 --with build123d python hardware/parts.py
It writes one STEP (for Fusion 360) and one STL (for the slicer) per part into hardware/out/.
"""
from pathlib import Path

from build123d import Box, Cylinder, Pos, Rot, export_step, export_stl

OUT = Path(__file__).parent / "out"

# Bought parts
ROD = 8.0             # smooth rod diameter
LM8 = (15.0, 24.0)    # LM8UU outer diameter, length
GUIDE = 3.0           # pen-lift guide rods
M3 = 3.4              # clearance hole for M3
NEMA = (42.3, 31.0, 22.5)  # NEMA 17 face, hole spacing, boss diameter
SG90 = (23.0, 12.5, 27.5)  # SG90 body length, width, tab hole spacing
PEN_D = 9.6           # Pilot V7 cartridge system: grip diameter, where the clamp holds it (JetPens)
PEN_MAX = 12.0        # widest part of the barrel, which must pass the top arm (JetPens)
GUIDE_X = 11.5        # guide rods left and right of the pen

# Fits for a typical FDM printer: change after a test print
PRESS = 0.15          # press fit: hole this much bigger than the part
SLIDE = 0.35          # sliding fit

# Layout
X_GAP = 40.0          # distance between the two X rods (along Y)
WALL = 4.0
BELT_Z = (6.0, 16.0)  # CoreXY: belt A and belt B run at two heights above the rod centres

def bore_x(d, length, x=0, y=0, z=0):
    return Pos(x, y, z) * Rot(0, 90, 0) * Cylinder(d / 2, length)

def bore_y(d, length, x=0, y=0, z=0):
    return Pos(x, y, z) * Rot(90, 0, 0) * Cylinder(d / 2, length)

def bore_z(d, length, x=0, y=0, z=0):
    return Pos(x, y, z) * Cylinder(d / 2, length)


def pen_carriage():
    """Rides the two X rods on four LM8UU bearings (two per rod). Belt clamps on top, pen lift in front."""
    L = 2 * LM8[1] + 2          # two bearings end to end
    W = X_GAP + LM8[0] + 2 * WALL
    H = LM8[0] + 2 * WALL
    body = Box(L, W, H)
    for y in (-X_GAP / 2, X_GAP / 2):
        body -= bore_x(LM8[0] + PRESS, L + 1, y=y)
        body -= bore_x(ROD + 2, L + 1, y=y)  # the rod passes the bearing ends freely
    # Belt clamps: a slot for each belt end, on both X ends of the top, at the two belt heights
    for i, (y, z) in enumerate(((6.0, BELT_Z[0]), (-6.0, BELT_Z[1]))):
        for x in (-L / 2 + 5, L / 2 - 5):
            post = Pos(x, y, H / 2 + z / 2 + 2) * Box(8, 10, z + 4)
            slot = Pos(x, y, H / 2 + z / 2 + 3) * Box(9, 1.6, z + 4)  # the belt end folds into this slot
            body += post
            body -= slot
    # Pen lift: a front plate with two arms that hold the 3 mm guide rods
    plate_y = -W / 2 - 3
    arms = (H / 2 + 4, -H / 2 - 14)  # z of the top and bottom arm centres; each arm is 5 thick
    top, bottom = arms[0] + 2.5, arms[1] - 2.5
    body += Pos(0, plate_y, (top + bottom) / 2) * Box(L, 6, top - bottom)  # the plate reaches both arms
    for z in arms:
        arm = Pos(0, plate_y - 10, z) * Box(34, 20, 5)
        for x in (-GUIDE_X, GUIDE_X):
            arm -= bore_z(GUIDE + PRESS, 6, x=x, y=plate_y - 14, z=z)
        arm -= bore_z(PEN_MAX + 1, 6, y=plate_y - 14, z=z)  # the pen passes through both arms
        body += arm
    # SG90 seat on the top arm, horn over the slider
    seat = Pos(-24, plate_y - 10, H / 2 + 12) * Box(SG90[1] + 6, 14, 12)
    seat -= Pos(-24, plate_y - 10, H / 2 + 12) * Box(SG90[1] + 0.4, 15, 8)
    body += seat
    return body


def pen_slider():
    """Holds the pen. Slides on the two 3 mm guide rods; its own weight presses the pen on the paper."""
    body = Box(34, 16, 14)
    for x in (-GUIDE_X, GUIDE_X):
        body -= bore_z(GUIDE + SLIDE, 15, x=x)
    body -= bore_z(PEN_D + PRESS, 15)
    body -= Pos(0, -6, 0) * Box(1.5, 8, 15)              # split, so the M3 screw clamps the pen
    body -= bore_x(M3, 12, y=-6, z=0)                    # clamp screw across the split
    body += Pos(0, 10, 5) * Box(12, 6, 4)                # tab the servo horn lifts
    body += Pos(0, 9, -3) * Box(10, 4, 6)                # pocket wall for an added weight (coins, nuts)
    return body


def y_carriage():
    """One per side (print one mirrored). Rides a Y rod on two LM8UU, clamps the X rod ends, carries two idlers."""
    L = X_GAP + LM8[0] + 2 * WALL       # along Y
    body = Box(30, L, LM8[0] + 2 * WALL)
    body -= bore_y(LM8[0] + PRESS, L + 1, x=-4)
    body -= bore_y(ROD + 2, L + 1, x=-4)
    for y in (-X_GAP / 2, X_GAP / 2):  # X rod ends: blind press-fit bores from the inner side
        body -= bore_x(ROD + PRESS, 14, x=12, y=y)
    for y, z in ((10.0, BELT_Z[0]), (-10.0, BELT_Z[1])):  # idler posts at the belt heights
        post = Pos(8, y, (LM8[0] + 2 * WALL) / 2 + z / 2 + 1) * Box(10, 10, z + 2)
        post -= bore_z(M3, z + 3, x=8, y=y, z=(LM8[0] + 2 * WALL) / 2 + z / 2 + 1)
        body += post
    return body


def motor_mount():
    """Back corners (print one mirrored). Holds a NEMA 17 face down and clamps the Y rod end."""
    face, spacing, boss = NEMA
    plate = Box(face + 2 * WALL, face + 2 * WALL, 5)
    plate -= bore_z(boss + 1, 6)
    for sx in (-1, 1):
        for sy in (-1, 1):
            plate -= bore_z(M3, 6, x=sx * spacing / 2, y=sy * spacing / 2)
    clamp = Pos(face / 2 + WALL + 8, 0, -9) * Box(16, 24, 22)
    clamp -= bore_y(ROD + PRESS, 20, x=face / 2 + WALL + 8, y=2, z=-9)
    foot = Pos(0, 0, -18) * Box(face + 2 * WALL, face + 2 * WALL, 4)
    return plate + clamp + foot + Pos(-(face / 2 + WALL - 2), 0, -9) * Box(4, face + 2 * WALL, 22)


def idler_corner():
    """Front corners (print one mirrored). Clamps the Y rod end and carries two idlers at the belt heights."""
    body = Box(30, 24, 22)
    body -= bore_y(ROD + PRESS, 20, x=-6, y=2)
    for x, z in ((6.0, BELT_Z[0]), (10.0, BELT_Z[1])):
        post = Pos(x, 0, 11 + z / 2 + 1) * Box(10, 10, z + 2)
        post -= bore_z(M3, z + 3, x=x, z=11 + z / 2 + 1)
        body += post
    return body


PARTS = {"pen_carriage": pen_carriage, "pen_slider": pen_slider, "y_carriage": y_carriage,
         "motor_mount": motor_mount, "idler_corner": idler_corner}

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, make in PARTS.items():
        part = make()
        assert part.is_valid, f"{name}: the solid is not valid"
        assert len(part.solids()) == 1, f"{name}: {len(part.solids())} separate pieces, not one"
        export_step(part, OUT / f"{name}.step")
        export_stl(part, OUT / f"{name}.stl")
        bb = part.bounding_box()
        print(f"{name:14} {bb.size.X:6.1f} x {bb.size.Y:6.1f} x {bb.size.Z:6.1f} mm, volume {part.volume / 1000:6.1f} cm3")
