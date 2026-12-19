"""The whole writing machine, for a clash check, and one STEP file of it (draft, 2026-11-27).

Bought parts (rods, motors, base board, the open book) are plain shapes. The base board top is z = 0.
The check moves the pen to the four corners of its travel and reports every pair of parts that overlap.

Run: uv run --no-project --python 3.12 --with build123d python hardware/assembly.py
"""
from itertools import combinations

from build123d import Compound, Cone, Cylinder, Plane, Pos, Rot, export_step, mirror

import parts as p

XR = p.YC_IN - p.X_ROD_IN + 250.0          # Y rod axis from the centre: 500 mm X rods end inside the Y carriages
Y_ROD, PAGE, BOOK_T = p.Y_ROD, p.PAGE, p.BOOK_T   # rods, the owner's page, the thickest book (one side of it, open)
GAP = 1.0                                  # the moving parts stop this far from the ends
YC_HALF = (p.X_GAP + p.LM8[0] + 2 * p.WALL) / 2
G_MAX = Y_ROD / 2 - 20 - YC_HALF - GAP     # gantry travel: the rod clamps take 20 mm at each end
PX_MAX = XR - p.YC_IN - (2 * p.LM8[1] + 2) / 2 - GAP
PX_MIN = -PX_MAX + p.HOME_LOSS             # the left end: the X home switch takes some travel
G_BACK = G_MAX - p.HOME_LOSS               # the back end: the Y home switch takes some travel
BOOK_Y = p.BOOK_Y                          # the whole book lies on the back boards
WEBCAM_Z = p.CAM_Z                         # underside of the webcam arm above the board: the webcam hangs about 400 mm over the book


def left_right(shape, x, y, z):
    """The left-side part at (-x, y, z) and its mirror image at (+x, y, z)."""
    return Pos(-x, y, z) * shape, Pos(x, y, z) * mirror(shape, Plane.YZ)


def frame():
    rz = p.ROD_Z
    # The base: the owner's 4 MDF boards. The electronics sit at the front, out of the carriage's path.
    B = __import__("build123d").Box
    (bw, bd), (fw, fd), t = p.BACK_BOARD, p.FRONT_BOARD, p.MDF
    boards = [Pos(sx * bw / 2, p.BOARD_BACK - bd / 2, -t / 2) * B(bw, bd, t) for sx in (-1, 1)]
    boards += [Pos(sx * fw / 2, p.SEAM_Y - fd / 2, -t / 2) * B(fw, fd, t) for sx in (-1, 1)]
    base = boards[0]
    for b in boards[1:]:
        base = base.fuse(b)
    out = {"base_board": base,
           "open_book": Pos(0, BOOK_Y, BOOK_T / 2) * B(2 * PAGE[0], PAGE[1], BOOK_T)}
    # Seam straps: one behind the book and two in front of it on the middle seams, one at each end of the cross seam
    for i, (x, y, turn) in enumerate(((0, 185, 0), (0, p.SEAM_Y - 160, 0), (0, p.SEAM_Y - 290, 0),
                                      (-400, p.SEAM_Y, 90), (400, p.SEAM_Y, 90))):
        out[f"board_strap_{i + 1}"] = Pos(x, y, 0) * Rot(0, 0, turn) * p.board_strap()
    out["motor_mount_L"] = left_right(p.motor_mount("A"), XR, Y_ROD / 2, rz)[0]
    out["motor_mount_R"] = left_right(p.motor_mount("B"), XR, Y_ROD / 2, rz)[1]
    out["idler_corner_L"], out["idler_corner_R"] = left_right(p.idler_corner(), XR, -Y_ROD / 2, rz)
    face, _, _, length = p.NEMA
    for side, belt, k in (("L", "A", 0), ("R", "B", 1)):
        mx, plate_top = p.motor_axis(belt)
        motor = Pos(mx, p.MOTOR_Y, plate_top - 6 - length / 2) * __import__("build123d").Box(face, face, length)
        out[f"motor_{side}"] = left_right(motor, XR, Y_ROD / 2, rz)[k]
    # Page turner, at rest. A finger is placed with a Plane: z along the servo shaft, x opposite to the arm,
    # so local +y (the "down" side of the arm) points down.
    def finger(shape, hub, shaft, arm, tilt_deg=0.0):
        import math
        t = math.radians(tilt_deg)
        ax = [-c for c in arm]                         # local -x runs along the arm
        x_dir = (ax[0] * math.cos(t), ax[1] * math.cos(t), math.sin(t) if True else 0)
        return Plane(origin=hub, x_dir=x_dir, z_dir=shaft).location * shape
    zl = p.shaft_z(p.MG90S)
    front = BOOK_Y - PAGE[1] / 2
    out["lifter_cradle"] = Pos(192, front - 26, 0) * Rot(0, 0, -90) * p.servo_cradle(p.MG90S)
    out["lifter_finger"] = finger(p.lifter_finger(), (194.5, front - 26, zl), (1, 0, 0), (0, 1, 0), 3.0)
    for side, sx in (("R", 1), ("L", -1)):
        cradle = Pos(215, BOOK_Y, 0) * Rot(0, 0, 90) * p.servo_cradle(p.MG90S, slot=p.CLAMP_SLOT)
        out[f"clamp_cradle_{side}"] = cradle if sx > 0 else mirror(cradle, Plane.YZ)
        out[f"clamp_finger_{side}"] = finger(p.clamp_finger(), (sx * 212.5, BOOK_Y, zl), (-sx, 0, 0), (0, -1, 0))
    za = p.shaft_z(p.MG996R, **p.MG996R_FIT)
    out["page_arm_cradle"] = Pos(0, front - 16.8, 0) * p.servo_cradle(p.MG996R, **p.MG996R_FIT)
    out["page_arm"] = finger(p.page_arm(), (0, front - 12.8, za), (0, 1, 0), (-1, 0, 0))   # rests on the left
    # Electronics (bought boards as plain boxes, each corner on two M3 nuts: 4.8 mm): heights include parts on top
    B2 = __import__("build123d").Box
    fy = p.SEAM_Y - p.FRONT_BOARD[1] + 4            # 4 mm in from the front edge of the base
    ex = 40                                         # right of the strap on the middle seam
    # The Uno R3 sits near the middle, so each motor cable (along the board edges) is under 0.9 m.
    # Its USB-B and power jacks face left. The Uno Q sits next to the XL4015: its 5 V wires stay short.
    out["uno_r3_cnc_shield"] = Pos(ex + 40, fy + 26.7, 16.5) * B2(68.6, 53.4, 33)   # drivers and heat sinks on top
    out["xl4015_buck"] = Pos(ex + 112, fy + 11.5, 10.5) * B2(54, 23, 21)
    out["uno_q"] = Pos(ex + 184, fy + 26.7, 10.5) * B2(68.6, 53.4, 21)
    out["breadboard"] = Pos(ex + 254, fy + 17.5, 4.5) * B2(45, 35, 9)
    # Webcam holder (phase 2): printed tubes, a post at the back edge and an arm to over the book centre
    py, t = p.CAM_POST_Y, p.CAM_T
    out["cam_foot"] = Pos(0, py, 0) * p.cam_foot()
    out["cam_tube_post_1"] = Pos(0, py, p.CAM_FOOT) * p.cam_tube(p.CAM_POST)
    out["cam_joiner"] = Pos(0, py, p.CAM_FOOT + p.CAM_POST) * p.cam_joiner()
    out["cam_tube_post_2"] = Pos(0, py, p.CAM_FOOT + p.CAM_POST + p.CAM_COLLAR) * p.cam_tube(p.CAM_POST)
    out["cam_elbow"] = Pos(0, py, WEBCAM_Z) * p.cam_elbow()
    arm_end = py - t / 2 - p.CAM_ARM
    out["cam_tube_arm"] = Pos(0, py - t / 2, WEBCAM_Z + t / 2) * Rot(90, 0, 0) * p.cam_tube(p.CAM_ARM)
    out["cam_cap"] = Pos(0, arm_end, WEBCAM_Z + t / 2) * p.cam_cap(BOOK_Y)
    rod_y = Rot(90, 0, 0) * Cylinder(p.ROD / 2, Y_ROD)
    out["y_rod_L"], out["y_rod_R"] = Pos(-XR, 0, rz) * rod_y, Pos(XR, 0, rz) * rod_y
    out["y_home_switch"] = Pos(-XR, Y_ROD / 2, rz) * p.home_switches()[1]
    return out


SLIDER_Z = (p.SLIDER_LOW, p.SLIDER_LOW + p.TRAVEL, BOOK_T + p.PEN_DROP - p.ROD_Z)   # slider centre from the rod centre: lowest (tip on the board), highest, tip on the thick book


RUB_X = 20 - p.RUB_SEAT_X   # rub servo shaft, left of the pen


def rub_lever_at(px, g, up=True):
    """The rub lever on its servo horn: up (rest) or down (pad on the page)."""
    plate_face = -(p.X_GAP + p.LM8[0] + 2 * p.WALL) / 2 - 6
    hub = (px - RUB_X, g + plate_face - 2 - 48.5 - p.SG90_TAB - 6, p.ROD_Z + p.RUB_Z + p.SG90[0] / 2 - p.SG90_SHAFT)
    return Plane(origin=hub, x_dir=(-1 if up else 1, 0, 0), z_dir=(0, -1, 0)).location * p.rub_lever()


def gantry(g, px, slider=0):
    rz = p.ROD_Z
    out = {}
    out["y_carriage_L"], out["y_carriage_R"] = left_right(p.y_carriage(), XR, g, rz)
    out["x_home_switch"] = Pos(-XR, g, rz) * p.home_switches()[0]
    out["pen_carriage"] = Pos(px, g, rz) * p.pen_carriage()
    out["pen_carriage_lower"] = Pos(px, g, rz) * p.pen_carriage_lower()
    out["tensioner_A"] = Pos(px - 2 - p.TENS_GAP, g + p.BELT_Y, rz + p.H / 2) * p.belt_tensioner("A")
    out["tensioner_B"] = Pos(px + 2 + p.TENS_GAP, g - p.BELT_Y, rz + p.H / 2) * Rot(0, 0, 180) * p.belt_tensioner("B")
    plate_face = -(p.X_GAP + p.LM8[0] + 2 * p.WALL) / 2 - 6        # front face of the carriage plate
    out["rub_bracket"] = Pos(px - 20, g + plate_face - 2, rz + p.RUB_Z) * p.rub_bracket()
    # Rub SG90 in its seat: tabs on the seat front face, shaft forward, near the upper end. Lever at rest points up.
    B = __import__("build123d").Box
    y_top = g + plate_face - 2 - 48.5 - p.SG90_TAB                # servo top face (the shaft side)
    out["rub_servo"] = (Pos(px - RUB_X, y_top + p.SG90_H / 2, rz + p.RUB_Z) * B(p.SG90[1], p.SG90_H, p.SG90[0])
                        + Pos(px - RUB_X, y_top + p.SG90_TAB - 1.25, rz + p.RUB_Z) * B(p.SG90[1], 2.5, 32.2))
    out["rub_lever"] = rub_lever_at(px, g, up=True)
    out["pen_slider"] = Pos(px, g + p.PEN_Y, rz + SLIDER_Z[slider]) * p.pen_slider()
    # The pen, 150 mm: a 20 mm cone to the tip, then the 12 mm barrel, leaning PEN_TILT forward from its tip.
    # The tip is straight below the slider centre, on the board when the slider is lowest.
    tip = rz + SLIDER_Z[slider] - p.PEN_DROP
    out["pen"] = Pos(px, g + p.PEN_Y, tip) * Rot(p.PEN_TILT, 0, 0) * (
        Pos(0, 0, 10) * Cone(0.5, p.PEN_MAX / 2, 20) + Pos(0, 0, 85) * Cylinder(p.PEN_MAX / 2, 130))
    B = __import__("build123d").Box
    y_top = g + p.PEN_Y - 5.5                                       # pen-lift servo top face (the shaft side)
    out["pen_servo"] = (Pos(px + p.LIFT_X, y_top + p.SG90_H / 2, rz + p.LIFT_Z0 + p.SG90[0] / 2) * B(p.SG90[1], p.SG90_H, p.SG90[0])
                        + Pos(px + p.LIFT_X, y_top + p.SG90_TAB - 1.25, rz + p.LIFT_Z0 + p.SG90[0] / 2) * B(p.SG90[1], 2.5, 32.2))
    # Pen-lift horn at rest, hanging: 4 mm in front of the servo top face, 4 mm wide, reach LIFT_R
    hx, hy, hz = px + p.LIFT_X, y_top - 4, rz + p.LIFT_SHAFT_Z
    out["pen_horn"] = Pos(hx, hy, hz - p.LIFT_R / 2) * B(4, 2, p.LIFT_R) + Pos(hx, hy, hz) * Rot(90, 0, 0) * Cylinder(3.5, 2)
    rod_x = Rot(0, 90, 0) * Cylinder(p.ROD / 2, 2 * 250.0)
    out["x_rod_F"], out["x_rod_B"] = Pos(0, g - p.X_GAP / 2, rz) * rod_x, Pos(0, g + p.X_GAP / 2, rz) * rod_x
    return out


FLANGE = 9.0       # outer radius of a GT2 20T idler or pulley flange
BELT_T = 1.4       # GT2 belt thickness
TRIM = 7.0         # belt ends stop this far short of each idler, where the belt meets its own flange


def belt_run(a, b, z):
    """A straight belt run between two tangent points (x, y), as a thin box, without its two ends."""
    import math
    (x0, y0), (x1, y1) = a, b
    n = math.hypot(x1 - x0, y1 - y0)
    return (Pos((x0 + x1) / 2, (y0 + y1) / 2, z) * Rot(0, 0, math.degrees(math.atan2(y1 - y0, x1 - x0)))
            * __import__("build123d").Box(n - 2 * TRIM, BELT_T, 6))


def belts(g, px):
    """Both belts (stacked CoreXY) and every idler and motor pulley, for gantry y = g and pen x = px.
    Each belt: pen carriage, its Y carriage idler, its motor, across the back, the other side's rod clamp idler,
    the other Y carriage idler, pen carriage. Belt A has its motor on the left, belt B on the right."""
    r = p.PULLEY_R
    back = Y_ROD / 2
    half = (2 * p.LM8[1] + 2) / 2                    # pen carriage half length
    out = {}
    for belt, k, s, side_m in (("A", 0, 1, -1), ("B", 1, -1, 1)):
        z = p.ROD_Z + p.BELTS[k]
        xi = p.IDLER_X if belt == "A" else p.B_X     # this belt's Y carriage idlers and motor, from the rod axis
        yc = g + s * p.BELT_Y                        # where the belt meets the pen carriage
        yi = yc + r                                  # Y carriage idler centre (the belt leaves at its bottom)
        ym = back + p.MOTOR_Y                        # motor shaft
        yo = back + (-10.0 if belt == "B" else -14.0)  # the other side's rod clamp idler for this belt
        xo = p.B_X if belt == "B" else p.IDLER_X
        m, o = side_m, -side_m                       # sign of x: the motor side and the idler side
        for nm, (x, y) in ((f"yc_idler_{belt}_L", (-XR + xi, yi)), (f"yc_idler_{belt}_R", (XR - xi, yi)),
                           (f"pulley_{belt}", (m * (XR - xi), ym)), (f"back_idler_{belt}", (o * (XR - xo), yo))):
            out[nm] = Pos(x, y, z) * Cylinder(FLANGE, p.IDLER_H)
        runs = [((px - half, yc), (-XR + xi, yc)), ((XR - xi, yc), (px + half, yc)),                        # carriage
                ((m * (XR - xi + r), yi), (m * (XR - xi + r), ym)),                                         # to motor
                ((o * (XR - xi + r), yi), (o * (XR - xo + r), yo)),                                         # to idler
                ((m * (XR - xi), ym + r), (o * (XR - xo), yo + r))]                                         # back
        for i, (a, b) in enumerate(runs):
            out[f"belt_{belt}{i}"] = belt_run(a, b, z)
    return out


# Parts that touch on purpose: a rod in the bores that hold it
HELD = {frozenset(s) for s in (("y_rod_L", "motor_mount_L"), ("y_rod_L", "idler_corner_L"), ("y_rod_L", "y_carriage_L"),
                               ("y_rod_R", "motor_mount_R"), ("y_rod_R", "idler_corner_R"), ("y_rod_R", "y_carriage_R"),
                               ("x_rod_F", "y_carriage_L"), ("x_rod_F", "y_carriage_R"), ("x_rod_F", "pen_carriage"), ("cam_foot", "cam_tube_post_1"), ("cam_tube_post_1", "cam_joiner"),
                               ("cam_joiner", "cam_tube_post_2"), ("cam_tube_post_2", "cam_elbow"), ("cam_elbow", "cam_tube_arm"),
                               ("cam_tube_arm", "cam_cap"), ("base_board", "cam_foot"),
                               ("x_rod_B", "y_carriage_L"), ("x_rod_B", "y_carriage_R"), ("x_rod_B", "pen_carriage"),
                               ("base_board", "open_book"), ("motor_L", "motor_mount_L"), ("motor_R", "motor_mount_R"),
                               ("pen_servo", "pen_carriage"),
                               ("rub_servo", "rub_bracket"), ("pen", "pen_slider"), ("pen", "open_book"), ("open_book", "lifter_finger"),
                               ("open_book", "clamp_finger_L"), ("open_book", "clamp_finger_R"))}


def clashes(shapes, min_mm3=1.0):
    found = []
    for (a, sa), (b, sb) in combinations(shapes.items(), 2):
        if frozenset((a, b)) in HELD:
            continue
        ba, bb = sa.bounding_box(), sb.bounding_box()      # skip the slow boolean when the boxes do not touch
        if (ba.max.X < bb.min.X or bb.max.X < ba.min.X or ba.max.Y < bb.min.Y or bb.max.Y < ba.min.Y
                or ba.max.Z < bb.min.Z or bb.max.Z < ba.min.Z):
            continue
        common = sa & sb
        vol = sum(s.volume for s in common.solids()) if common else 0.0
        if vol > min_mm3:
            found.append((a, b, round(vol, 1)))
    return found


if __name__ == "__main__":
    static = frame()
    print(f"Y rod axes at x = +-{XR:.0f}; gantry travel y {-G_MAX:.0f} to {G_BACK:.0f}; pen travel x {PX_MIN:.0f} to {PX_MAX:.0f}, "
          f"y {BOOK_Y - G_MAX:.0f} to {BOOK_Y + G_BACK:.0f}")
    print(f"Book: x +-{PAGE[0]:.0f}, y {BOOK_Y - PAGE[1] / 2:.0f} to {BOOK_Y + PAGE[1] / 2:.0f}; "
          f"carriage bottom {p.ROD_Z + p.CARRIAGE_LOW:.1f} mm above the board, book top {BOOK_T:.0f}")
    board = static["base_board"].bounding_box()
    for name, s in static.items():                 # everything that stands on the board must stay on it
        b = s.bounding_box()
        if abs(b.min.Z) < 0.01 and name != "base_board" and not name.startswith("riser") and (b.min.X < board.min.X or b.max.X > board.max.X
                                                              or b.min.Y < board.min.Y or b.max.Y > board.max.Y):
            print("OFF THE BOARD", name)
    bad = clashes(static)
    for g in (-G_MAX, 0.0, G_BACK):             # corners, edge midpoints and the centre of the travel
        for px in (PX_MIN, 0.0, PX_MAX):
            for sl in (0, 1, 2):
                off_page = abs(g + p.PEN_Y - BOOK_Y) > PAGE[1] / 2      # the pen goes down only over the page
                in_clamp = abs(px) > 196 and abs(g) < 26                    # no-write zone under the clamp pads (spec 7)
                bad += [c + ((g, px),) for c in clashes({**static, **gantry(g, px, sl), **belts(g, px)})
                        if (c[0] not in static or c[1] not in static)
                        and not (sl != 1 and (off_page or in_clamp) and {"pen", "pen_slider"} & set(c[:2]))
                        and not (sl == 0 and set(c[:2]) == {"pen_slider", "open_book"})]   # tip on the board: a thin page here; sl 2 checks the thick book
    # Turner swings, inside the limits in the spec (section 7): (finger, shaft axis, turn per step, steps, gantry (y, x))
    from build123d import Axis
    zl, za, front = p.shaft_z(p.MG90S), p.shaft_z(p.MG996R, **p.MG996R_FIT), BOOK_Y - PAGE[1] / 2
    horn_axis = Axis((p.LIFT_X, p.PEN_Y - 5.5 - 4, p.ROD_Z + p.LIFT_SHAFT_Z), (0, -1, 0))   # gantry at (0, 0)
    swings = [("pen_horn", horn_axis, -10, 18, (0.0, 0.0)),        # swings left and up under the shelf
              ("page_arm", Axis((0, front - 12.8, za), (0, 1, 0)), 5, 35, (G_BACK, 0.0)),
              ("lifter_finger", Axis((194.5, front - 26, zl), (1, 0, 0)), 5, 18, (BOOK_Y - p.PEN_Y - 85.0, 155.0)),
              ("lifter_finger", Axis((194.5, front - 26, zl), (1, 0, 0)), 5, 18, (G_BACK, 155.0)),
              ("clamp_finger_R", Axis((212.5, BOOK_Y, zl), (-1, 0, 0)), 10, 9, (G_BACK, 0.0)),
              ("clamp_finger_L", Axis((-212.5, BOOK_Y, zl), (1, 0, 0)), -10, 9, (G_BACK, 0.0))]
    for name, axis, step, n, (g, px) in swings:
        here = {**static, **gantry(g, px), **belts(g, px)}
        skip = (name, "open_book", "pen_slider" if name == "pen_horn" else "")   # the horn lifts the slider: that is its job
        others = {k: v for k, v in here.items() if k not in skip}
        for i in range(1, n + 1):
            bad += [c + ((name, i * step),) for c in clashes({name: here[name].rotate(axis, i * step), **others})
                    if name in c[:2]]
    for c in sorted(set(bad)):
        print("CLASH", *c)
    print(f"{len(set(bad))} clashes")
    shapes = {**static, **gantry(0.0, 0.0), **belts(0.0, 0.0)}
    children = []
    for name, shape in shapes.items():
        shape.label = name
        children.append(shape)
    export_step(Compound(children=children, label="writing_machine"), p.OUT / "assembly.step")
