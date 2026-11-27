"""The whole writing machine, for a clash check and for Fusion 360 (draft, 2026-11-27).

Bought parts (rods, motors, base board, the open book) are plain shapes. The base board top is z = 0.
The check moves the pen to the four corners of its travel and reports every pair of parts that overlap.

Run: uv run --no-project --python 3.12 --with build123d python hardware/assembly.py
"""
from itertools import combinations

from build123d import Compound, Cylinder, Plane, Pos, Rot, export_step, mirror

import parts as p

XR = p.YC_IN - p.X_ROD_IN + 250.0          # Y rod axis from the centre: 500 mm X rods end inside the Y carriages
Y_ROD = 400.0                              # Y rods run from y = -200 to +200
PAGE = (210.0, 279.4)                      # one page (owner, 2026-11-27); the open book is two pages wide
BOOK_T = 12.0                              # the open book is at most this thick on one side
GAP = 1.0                                  # the moving parts stop this far from the ends
YC_HALF = (p.X_GAP + p.LM8[0] + 2 * p.WALL) / 2
G_MAX = Y_ROD / 2 - 20 - YC_HALF - GAP     # gantry travel: the rod clamps take 20 mm at each end
PX_MAX = XR - p.YC_IN - (2 * p.LM8[1] + 2) / 2 - GAP
MAST_Y = 240.0                             # the webcam mast stands behind the gantry, between the motors
MAST_H = 430.0                             # mast length: the webcam ends up about 400 mm above the book
BOOK_Y = p.PEN_Y                           # the book centre sits under the pen when the gantry is centred


def left_right(shape, x, y, z):
    """The left-side part at (-x, y, z) and its mirror image at (+x, y, z)."""
    return Pos(-x, y, z) * shape, Pos(x, y, z) * mirror(shape, Plane.YZ)


def frame():
    rz = p.ROD_Z
    out = {"base_board": Pos(0, 14, -6) * __import__("build123d").Box(600, 500, 12),
           "open_book": Pos(0, BOOK_Y, BOOK_T / 2) * __import__("build123d").Box(2 * PAGE[0], PAGE[1], BOOK_T)}
    out["motor_mount_L"], out["motor_mount_R"] = left_right(p.motor_mount(), XR, Y_ROD / 2, rz)
    out["idler_corner_L"], out["idler_corner_R"] = left_right(p.idler_corner(), XR, -Y_ROD / 2, rz)
    face, _, _, length = p.NEMA
    motor = Pos(p.IDLER_X, p.MOTOR_Y, p.BELTS[0] - 8 - 5 - length / 2) * __import__("build123d").Box(face, face, length)
    out["motor_L"], out["motor_R"] = left_right(motor, XR, Y_ROD / 2, rz)
    B = __import__("build123d").Box
    out["mast_foot"] = Pos(0, MAST_Y, 2.5) * p.mast_foot()
    out["mast"] = Pos(0, MAST_Y, 5 + MAST_H / 2) * B(20, 20, MAST_H)                    # bought extrusion
    out["arm_elbow"] = Pos(0, MAST_Y, MAST_H + 5) * p.arm_elbow()
    arm_len = MAST_Y - 25 - BOOK_Y
    out["arm"] = Pos(0, MAST_Y - 25 - arm_len / 2, MAST_H + 5) * B(20, arm_len, 20)     # bought extrusion
    out["camera_plate"] = Pos(0, BOOK_Y, MAST_H + 5) * p.camera_plate()
    rod_y = Rot(90, 0, 0) * Cylinder(p.ROD / 2, Y_ROD)
    out["y_rod_L"], out["y_rod_R"] = Pos(-XR, 0, rz) * rod_y, Pos(XR, 0, rz) * rod_y
    return out


def gantry(g, px):
    rz = p.ROD_Z
    out = {}
    out["y_carriage_L"], out["y_carriage_R"] = left_right(p.y_carriage(), XR, g, rz)
    out["pen_carriage"] = Pos(px, g, rz) * p.pen_carriage()
    rod_x = Rot(0, 90, 0) * Cylinder(p.ROD / 2, 2 * 250.0)
    out["x_rod_F"], out["x_rod_B"] = Pos(0, g - p.X_GAP / 2, rz) * rod_x, Pos(0, g + p.X_GAP / 2, rz) * rod_x
    return out


# Parts that touch on purpose: a rod in the bores that hold it
HELD = {frozenset(s) for s in (("y_rod_L", "motor_mount_L"), ("y_rod_L", "idler_corner_L"), ("y_rod_L", "y_carriage_L"),
                               ("y_rod_R", "motor_mount_R"), ("y_rod_R", "idler_corner_R"), ("y_rod_R", "y_carriage_R"),
                               ("x_rod_F", "y_carriage_L"), ("x_rod_F", "y_carriage_R"), ("x_rod_F", "pen_carriage"),
                               ("x_rod_B", "y_carriage_L"), ("x_rod_B", "y_carriage_R"), ("x_rod_B", "pen_carriage"),
                               ("base_board", "open_book"), ("motor_L", "motor_mount_L"), ("motor_R", "motor_mount_R"),
                               ("mast", "mast_foot"), ("mast", "arm_elbow"), ("arm", "arm_elbow"), ("arm", "camera_plate"))}


def clashes(shapes, min_mm3=1.0):
    found = []
    for (a, sa), (b, sb) in combinations(shapes.items(), 2):
        if frozenset((a, b)) in HELD:
            continue
        common = sa & sb
        vol = sum(s.volume for s in common.solids()) if common else 0.0
        if vol > min_mm3:
            found.append((a, b, round(vol, 1)))
    return found


if __name__ == "__main__":
    static = frame()
    print(f"Y rod axes at x = +-{XR:.0f}; gantry travel y +-{G_MAX:.0f}; pen travel x +-{PX_MAX:.0f}, "
          f"y {BOOK_Y - G_MAX:.0f} to {BOOK_Y + G_MAX:.0f}")
    print(f"Book: x +-{PAGE[0]:.0f}, y {BOOK_Y - PAGE[1] / 2:.0f} to {BOOK_Y + PAGE[1] / 2:.0f}; "
          f"carriage bottom {p.ROD_Z + p.CARRIAGE_LOW:.1f} mm above the board, book top {BOOK_T:.0f}")
    bad = clashes(static)
    for g in (-G_MAX, G_MAX):
        for px in (-PX_MAX, PX_MAX):
            bad += [c + ((g, px),) for c in clashes({**static, **gantry(g, px)}) if c[0] not in static or c[1] not in static]
    for c in sorted(set(bad)):
        print("CLASH", *c)
    print(f"{len(set(bad))} clashes")
    shapes = {**static, **gantry(0.0, 0.0)}
    children = []
    for name, shape in shapes.items():
        shape = Rot(-90, 0, 0) * shape  # Fusion 360 shows Y as up; this model has Z up
        shape.label = name
        children.append(shape)
    export_step(Compound(children=children, label="writing_machine"), p.OUT / "assembly.step")
