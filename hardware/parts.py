"""Writing machine parts (2026-12-19: 500 mm Y rods, notebooks up to 30 mm thick, printed corner columns, 4 home boards).

CoreXY on 8 mm rods with LM8UU bearings, GT2 6 mm belts on two levels, NEMA 17 motors, an SG90 pen lift.
Units are mm. Z points up. The X rods run along X (across the open book); the Y rods run along Y.

Each part has its own origin on the rod it rides or holds, with z = 0 at the rod centre. Left-side parts
point inward along +x; the right-side copies are mirrored in assembly.py.

Run: uv run --no-project --python 3.12 --with build123d python hardware/parts.py
It writes one STEP (for FreeCAD or the cad viewer) and one STL per part into hardware/out/, and the print phases
into hardware/out/print/.
"""
import math
from pathlib import Path

from build123d import Box, Cylinder, Pos, Rot, export_step, export_stl

OUT = Path(__file__).parent / "out"

# Bought parts
ROD = 8.0             # smooth rod diameter
LM8 = (15.0, 24.0)    # LM8UU outer diameter, length
GUIDE = 6.0           # pen-lift guides: 6 x 60 mm hardened dowel pins, bought at length (the owner has no saw)
GUIDE_L = 60.0
M3 = 3.4              # clearance hole for M3
M3_TAP = 2.8          # an M3 screw cuts its own thread in a PLA hole this size
NEMA_HOLE = 4.5       # depth of the M3 threads in the motor face
NEMA = (42.3, 31.0, 22.5, 40.0)  # NEMA 17 face, hole spacing, boss diameter, body length (17HS4401S: 40 mm)
SG90 = (23.0, 12.5, 27.5)  # SG90 body length, width, tab hole spacing
SG90_H = 22.7         # SG90 body height (the shaft side is the top)
SG90_TAB = 6.8        # SG90 mounting tabs: their back face is this far below the top face
SG90_SHAFT = 5.9      # SG90 shaft centre from the near end of the body
LIFT_X = -15.5        # pen-lift servo shaft, from the pen axis (left of the pen)
LIFT_R = 18.0         # pen-lift horn (printed lift_horn, glued to the SG90 horn): shaft to the tip that lifts the shelf
PEN_D = 9.6           # Pilot V7 cartridge system: grip diameter, where the clamp holds it (JetPens)
PEN_MAX = 12.0        # widest part of the barrel (JetPens)
GUIDE_X = 11.5        # guide rods left and right of the pen
# The pen leans: the owner's test (2026-12-17) gave bolder, darker lines at a slant than with the pen upright.
# The guide rods stay vertical and only the pen leans, so the tip lands on the same x, y at every paper height.
PEN_TILT = 45.0       # pen angle from vertical; the top leans forward (-y), toward the writer
PEN_GRIP = 28.3       # clamp centre, along the pen from its tip (the clamp holds 20 to 36 mm from the tip)
IDLER_H = 8.5 + 2 * 0.6  # one GT2 idler (8.5 mm wide, typical: measure yours) and a 5 mm M3 washer under and over it

# Fits for a typical FDM printer: change after a test print
PRESS = 0.15          # press fit: hole this much bigger than the part
PRESS_H = 0.15        # press fit in a horizontal (teardrop) hole: tune it on the fit test's horizontal holes
SLIDE = 0.35          # sliding fit

# Layout (the notebook is 210 x 279.4 mm per page, so the open book is 420 x 279.4 mm)
BOOK_T = 30.0         # thickest notebook (closed): at the first pages one side of the open book is this thick
ROD_Z = 50.0          # rod centres above the board: the lower guide arm clears a 30 mm book by 3.5 mm
MDF = 18.0            # the owner's home MDF boards are 18 to 20 mm thick: the screw checks use the thinnest
Y_ROD = 500.0         # Y rods run from y = -250 to +250: pen travel up to 387 mm (the Y home switch takes 8 mm)
# Each frame corner part stands on the board on its own printed column (no saw is needed) and is held by 4 x 20 mm
# wood screws through its feet. Every belt height comes from the printed part.
X_GAP = 40.0          # distance between the two X rods (along Y)
WALL = 4.0
H = LM8[0] + 2 * WALL  # height of every bearing block; its top is at z = H / 2
BELTS = (20.0, 32.0)  # belt A and belt B centre heights above the rod centres (stacked CoreXY)
BELT_Y = 6.0          # each belt meets the pen carriage this far from its centre line (A at +y, B at -y)
PULLEY_R = 6.4        # GT2 20-tooth pulley and idler pitch radius
IDLER_X = 12.0        # belt A idlers and the belt A motor pulley sit this far inward from the Y rod axis
B_X = -1.0            # belt B idlers and the belt B motor pulley: here, so their posts clear the belt A idlers
YC_IN = 26.0          # inner face of a Y carriage, from the Y rod axis
X_ROD_IN = 16.0       # how far an X rod goes into a Y carriage
# Home switches (2026-12-19): two KW11 roller-lever micro switches, both at the back-left home corner. Measure yours:
SWITCH = (27.8, 15.9, 10.3)   # length (the lever side), height (lever side to terminal side), thickness
SW_HOLES = 22.2       # the two 3.1 mm holes: this far apart, along the length
SW_HOLE_IN = 5.1      # the hole line: this far from the terminal side
HOME_LOSS = 8.0       # travel lost at each home end: the roller sticks out about 5 mm and GRBL backs off after the click


def _tear_top(r, length, axis):
    """The part of a teardrop above a horizontal hole: 45 degree sides from the tangent points, flat at the hole top.
    The hole then prints with no support inside and keeps its size (all parts print with +z up)."""
    side, clip = 2 * r, Pos(0, 0, r * (1 + 0.5 ** 0.5) / 2)
    if axis == "x":
        return Rot(45, 0, 0) * Box(length, side, side) & clip * Box(length, 2 * side, r * (1 - 0.5 ** 0.5))
    return Rot(0, 45, 0) * Box(side, length, side) & clip * Box(2 * side, length, r * (1 - 0.5 ** 0.5))


def bore_x(d, length, x=0, y=0, z=0, tear=False):
    hole = Rot(0, 90, 0) * Cylinder(d / 2, length)
    return Pos(x, y, z) * (hole + _tear_top(d / 2, length, "x") if tear else hole)


def bore_y(d, length, x=0, y=0, z=0, tear=False):
    hole = Rot(90, 0, 0) * Cylinder(d / 2, length)
    return Pos(x, y, z) * (hole + _tear_top(d / 2, length, "y") if tear else hole)


def bore_z(d, length, x=0, y=0, z=0):
    return Pos(x, y, z) * Cylinder(d / 2, length)


def box(x0, x1, y0, y1, z0, z1):
    """A box from its corner coordinates."""
    return Pos((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2) * Box(x1 - x0, y1 - y0, z1 - z0)


def idler_post(x, y, belt_z, base_z):
    """A post whose top carries one idler centred on belt_z, with a hole for its M3 bolt."""
    top = belt_z - IDLER_H / 2
    return box(x - 4.5, x + 4.5, y - 4.5, y + 4.5, base_z, top) - bore_z(M3_TAP, 18, x, y, top - 9 + 0.5)   # 2 mm past the M3 x 25 tip


def pen_carriage():
    """Rides the two X rods on four LM8UU bearings (two per rod). Belt clamps on top, pen lift in front.

    Origin: midway between the X rods. The pen is at x = 0, y = PEN_Y.
    """
    L = 2 * LM8[1] + 2          # two bearings end to end
    W = X_GAP + LM8[0] + 2 * WALL
    body = Box(L, W, H)
    for y in (-X_GAP / 2, X_GAP / 2):
        body -= bore_x(LM8[0] + PRESS_H, L + 1, y=y, tear=True)
        body -= bore_x(ROD + 2, L + 1, y=y, tear=True)  # the rod passes the bearing ends freely
    # Belt clamps: a post at each X end per belt; the belt end folds down into the open slot. Belt A ends in a
    # tensioner block on the left (its left post only guides it), belt B on the right (see belt_tensioner).
    for y, belt in ((BELT_Y, BELTS[0]), (-BELT_Y, BELTS[1])):
        for x in (-L / 2 + 5, L / 2 - 5):
            body += box(x - 4, x + 4, y - 5, y + 5, H / 2, belt + 5)
            body -= box(x - 5, x + 5, y - 1.1, y + 1.1, belt - 4, belt + 6)
    # Tensioner anchor in the middle: an M3 x 25 screw per belt goes through its block (head on the block's outer
    # face) and threads into the anchor. Turn it with a 2 mm hex key through the hole in the guide post.
    body += box(-2, 2, -BELT_Y - 6, BELT_Y + 6, H / 2, H / 2 + TENS_Z + 3.5)
    for y, x, s, belt in ((BELT_Y + TENS_Y, -L / 2 + 5, 1, BELTS[0]), (-BELT_Y - TENS_Y, L / 2 - 5, -1, BELTS[1])):
        body += box(x - 4, x + 4, *sorted((s * (BELT_Y + 5), s * (BELT_Y + 6.5))), H / 2, belt + 5)   # guide post 1.5 mm wider outward
        body -= bore_x(M3_TAP, 5, y=y, z=H / 2 + TENS_Z)
        body -= bore_x(3.0, 10, x=x, y=y, z=H / 2 + TENS_Z)   # hex key hole: 0.9 mm from the belt slot, 1.5 mm from the outside
    # Pen lift: a front plate with two arms that hold the 6 mm guide rods
    plate_y = -W / 2 - 3
    top = ARMS[0] + 2.5
    # The plate stops at the body bottom, so the whole part prints flat on the bed with no support under the body.
    # The lower arm is its own part (pen_carriage_lower), held by two M3 x 25 screws up into these holes.
    body += box(-L / 2, L / 2, plate_y - 3, plate_y + 3, -H / 2, top)
    for z in (RUB_Z - 6, RUB_Z + 6):                            # rub bracket (phase 2): two M3 x 10
        body -= bore_y(M3_TAP, 7, x=-L / 2 + 5, y=plate_y, z=z)
    for x in LOWER_SCREWS:
        body -= bore_z(M3_TAP, 26, x=x, y=LOWER_Y, z=-H / 2)     # 13 mm deep: 2 mm past the M3 x 16 tip
    body += guide_arm(ARMS[0])
    # Pen-lift SG90 above the top arm, shaft pointing forward (-y), body along z. Its horn swings in front of the
    # slider (left half only) and lifts the slider's shelf. The seat plate stays 1 mm clear of the pen barrel.
    sx, z0 = LIFT_X, LIFT_Z0
    y_tab = PEN_Y - 5.5 + SG90_TAB                       # back face of the servo tabs = front face of the seat plate
    plate = box(-L / 2, -7, y_tab, y_tab + 4, top, z0 + SG90[0] + 5)
    plate -= box(sx - SG90[1] / 2 - 0.2, sx + SG90[1] / 2 + 0.2, y_tab - 1, y_tab + 5, z0 - 0.2, z0 + SG90[0] + 0.2)
    zc = z0 + SG90[0] / 2
    for z in (zc - SG90[2] / 2, zc + SG90[2] / 2):   # self-tapping screws through the servo tabs
        plate -= bore_y(2.2, 10, x=sx, y=y_tab + 2, z=z)
    rib = box(-L / 2, -L / 2 + 3, y_tab + 4, plate_y + 3, top, z0 + SG90[0] / 2)   # back to the carriage plate
    return body + plate + rib


PEN_Y = -(X_GAP + LM8[0] + 2 * WALL) / 2 - 3 - 14   # pen axis from the carriage centre line
ARM_T = 5.0           # guide arm thickness
SLIDER_H = 14.0       # pen slider body height
TRAVEL = 35.0         # pen slider travel: the tip goes from the board to 35 mm, above a 30 mm book
# z of the upper and lower guide arm centres. The lower arm is just under the carriage body; the slider travels above it.
ARMS = (-H / 2 - ARM_T / 2 + ARM_T + TRAVEL + SLIDER_H, -H / 2 - ARM_T / 2)
SLIDER_LOW = ARMS[1] + ARM_T / 2 + SLIDER_H / 2      # slider centre on the lower arm, from the rod centre
PEN_DROP = ROD_Z + SLIDER_LOW   # the tip is this far straight below the slider centre: on the board at the lowest slider
LOWER_SCREWS = (-15.0, 15.0)     # x of the two M3 x 16 screws that hold pen_carriage_lower
RUB_Z = 2.0           # rub bracket origin above the rod centre: its servo seat clears a 30 mm book
LOWER_Y = -(X_GAP + LM8[0] + 2 * WALL) / 2 - 1.5  # their y: in the plate, 3 mm from its front face


def guide_arm(z, slot=False):
    """An arm that holds the two 6 mm guide rods (press fit). The lower arm has a slot, open at the front: the
    leaning pen passes through it near its tip."""
    plate_y = -(X_GAP + LM8[0] + 2 * WALL) / 2 - 3
    arm = Pos(0, plate_y - 10, z) * Box(34, 20, 5)
    for x in (-GUIDE_X, GUIDE_X):
        arm -= bore_z(GUIDE + PRESS, 6, x=x, y=PEN_Y, z=z)
    return arm - box(-6.5, 6.5, plate_y - 21, PEN_Y + 3, z - 3, z + 3) if slot else arm


def pen_carriage_lower():
    """The lower guide arm and the plate below the pen carriage body: a 5 mm web, flat at both ends, so both
    parts print with no support. Two M3 x 16 screws go up through the web into the carriage. Origin: as the pen
    carriage."""
    W = X_GAP + LM8[0] + 2 * WALL
    L = 2 * LM8[1] + 2
    plate_y = -W / 2 - 3
    web = box(-L / 2, L / 2, plate_y - 3, -W / 2 + 6, ARMS[1] - 2.5, -H / 2)
    for x in LOWER_SCREWS:
        web -= bore_z(M3, 20, x=x, y=LOWER_Y, z=-H / 2 - 8)
    return web + guide_arm(ARMS[1], slot=True)
LIFT_Z0 = ARMS[0] + 7.5                              # pen-lift servo body bottom, from the rod centre: tabs clear the arm
LIFT_SHAFT_Z = LIFT_Z0 + SG90_SHAFT                  # horn centre height, from the rod centre
SHELF_Z = LIFT_SHAFT_Z - LIFT_R + 0.5 - SLIDER_LOW   # lift shelf bottom above the slider centre: 0.5 mm over the hanging horn
CARRIAGE_LOW = ARMS[1] - 2.5                         # lowest point of the pen carriage (its lower part), from the rod centre


TENS_Y = 3.5          # tensioner screw: this far outward from its belt
TENS_Z = 3.5          # tensioner screw: this far above the pen carriage top
TENS_GAP = 5.0        # tensioner travel: gap from the block to the anchor at the start


def belt_tensioner(belt="A"):
    """Holds one belt end on the pen carriage top. The belt passes the guide post and folds into the open slot, as
    at a clamp post. An M3 x 25 button-head screw goes through the block (head on its outer face) and threads into
    the middle anchor: it pulls the block (and the belt) tight. Stop at a 1 mm gap (4 mm of travel): the screw tip
    then stays 0.5 mm short of the far clamp post. The block is 6.5 mm long, so the 1.65 mm head fits before the
    guide post. Origin: the face toward the anchor, on the carriage top.
    Belt A: block left of the anchor, as drawn. Belt B: turned 180 degrees about z (assembly.py)."""
    belt_z = BELTS[0 if belt == "A" else 1] - H / 2
    block = box(-6.5, 0, -6, 6, 0, belt_z + 5)
    block -= box(-7.5, 1, -1.1, 1.1, belt_z - 4, belt_z + 6)
    return block - bore_x(M3, 8, x=-3.25, y=TENS_Y, z=TENS_Z)


def pen_clamp_centre():
    """Clamp centre from the slider centre (y, z): PEN_GRIP up the pen from the tip."""
    t = math.radians(PEN_TILT)
    return -PEN_GRIP * math.sin(t), -PEN_DROP + PEN_GRIP * math.cos(t)


def pen_slider():
    """Holds the pen. Slides on the two guide rods; its own weight presses the pen on the paper.
    The pen leans PEN_TILT forward. A clamp below the front of the slider holds it, so the tip is straight below the
    slider centre. An M3 x 25 bolt and nut across the two clamp ears (on the right) squeeze the split and clamp the pen.
    A web joins the clamp to the slider front, 2 mm in front of the lower guide arm.
    A finger in front, right of the horn, carries a shelf that the pen-lift horn lifts from below.
    Print it turned as pen_slider_print gives it."""
    body = Box(34, 16, 14)
    for x in (-GUIDE_X, GUIDE_X):
        body -= bore_z(GUIDE + SLIDE, 15, x=x)
    body += box(-11, -7, -13, -6, 3.5, SHELF_Z + 3)     # finger, 2.5 mm right of the hanging horn
    # The shelf (in the horn's plane) stays left of the hanging horn; a bridge in front of the horn joins it to the finger
    body += box(LIFT_X - LIFT_R - 2, LIFT_X - 4, -12.5, -7.5, SHELF_Z, SHELF_Z + 3)   # 0.5 mm clear of the horn hub on a thick book
    body += box(LIFT_X - LIFT_R - 2, -7, -16, -12.5, SHELF_Z, SHELF_Z + 3)
    body += Pos(0, 9.25, -3) * Box(10, 2.5, 6)           # pocket wall for an added weight (coins, nuts)
    # Clamp, drawn with the pen along local z, then turned to the pen angle. Local +y points to the slider.
    clamp = Cylinder(PEN_D / 2 + 3.5, 16) + Pos(10.5, 0, 0) * Box(5, 12, 16)          # ears on the right
    web = Pos(0, 12, 0) * Box(12, 24, 16)
    column = box(-6, 6, -14, -8, pen_clamp_centre()[1], 0)   # up from the clamp to the slider body, in front of the lower arm
    clamp -= Pos(8.75, 0, 0) * Box(9, 1.5, 17)                                         # split from the pen to the ears
    clamp -= bore_y(M3, 13, x=10.5)                                                    # clamp bolt across the ears
    cy, cz = pen_clamp_centre()
    turned = Pos(0, cy, cz) * Rot(PEN_TILT, 0, 0) * (clamp + web)
    body += (turned + column) & box(-30, 30, -60, -8, -90, 20)   # the web stops at the slider front face, clear of the lower arm
    body -= Pos(0, cy, cz) * Rot(PEN_TILT, 0, 0) * Cylinder((PEN_D + PRESS) / 2, 60)
    body -= Pos(0, cy, cz) * Rot(PEN_TILT, 0, 0) * Pos(0, 0, 38) * Cylinder(PEN_MAX / 2 + 0.5, 60)   # barrel above the clamp
    body -= Pos(0, cy, cz) * Rot(PEN_TILT, 0, 0) * Pos(8.75, 0, 0) * Box(9, 1.5, 17)  # the split also through the web
    # A 1.4 mm chamfer on the back lower edge, square to the pen: in the print pose it is the flat face on the plate
    body -= Pos(0, 0, -PEN_DROP) * Rot(PEN_TILT, 0, 0) * Pos(0, 0, 15 - 50) * Box(100, 100, 100)
    return body


def pen_slider_print():
    """The pen slider as it prints: turned so the pen bore is vertical. Almost every face is then at 45 degrees, and the
    slicer adds only a little support (about 2 cm3, against 18 cm3 upright)."""
    return Rot(-PEN_TILT, 0, 0) * pen_slider()


def y_carriage():
    """Left side; the right one is mirrored. Rides a Y rod on two LM8UU, holds the X rod ends, carries two idlers.
    Both idlers send their belt back, toward the motor mounts (standard CoreXY).

    Origin: on the Y rod axis, midway between the X rods.
    """
    L = X_GAP + LM8[0] + 2 * WALL       # along Y
    body = box(-11.5, YC_IN, -L / 2, L / 2, -H / 2, H / 2)
    body -= bore_y(LM8[0] + PRESS_H, L + 1, tear=True)
    body -= bore_y(ROD + 2, L + 1, tear=True)
    for y in (-X_GAP / 2, X_GAP / 2):  # X rod ends: blind press-fit bores from the inner face
        body -= bore_x(ROD + PRESS_H, X_ROD_IN + 2, x=YC_IN - X_ROD_IN / 2, y=y, tear=True)   # 1 mm deeper: a rod up to 2 mm long still fits
    # Each idler turns its belt from along X (at y = +-BELT_Y, to the pen carriage) to along +Y, on its outer side
    body += idler_post(IDLER_X, BELT_Y + PULLEY_R, BELTS[0], H / 2)
    body += idler_post(B_X, -BELT_Y + PULLEY_R, BELTS[1], H / 2)
    # X home switch (left carriage only), flat on the top face at the inner edge, roller end at the back: the left
    # belt B clamp post of the pen carriage presses the roller. Two M3 x 16 into these pilots.
    for y in (-SW_HOLES / 2, SW_HOLES / 2):
        body -= bore_z(M3_TAP, 10, x=YC_IN - SWITCH[1] + SW_HOLE_IN, y=-L / 2 + SWITCH[0] / 2 + y, z=H / 2 - 5)
    return body


SW_TOP = 5.5          # Y home switch top, above the rod centre: under the motor plate


def home_switches():
    """The two switches as plain shapes (body, terminals, roller), for the clash check. X: in left Y carriage
    coordinates. Y: in belt A motor mount coordinates, on the clamp's inner face, lever edge flush with its front."""
    L, (sl, sh, st) = X_GAP + LM8[0] + 2 * WALL, SWITCH
    x0, y1 = YC_IN - sh, -L / 2 + sl
    x_sw = (box(x0, YC_IN, -L / 2, y1, H / 2, H / 2 + st) + box(x0 - 6, x0, -L / 2 + 4, y1 - 4, H / 2, H / 2 + st)
            + box(YC_IN, YC_IN + 5, y1 - 5, y1, H / 2 + 2.5, H / 2 + st - 2.5))
    y_sw = (box(20, 20 + st, -20, -20 + sh, SW_TOP - sl, SW_TOP) + box(20, 20 + st, -20 + sh, -20 + sh + 6, SW_TOP - sl + 4, SW_TOP - 4)
            + box(22.5, 20 + st - 2.5, -25, -20, SW_TOP - 5, SW_TOP))
    return x_sw, y_sw


MOTOR_Y = 25.0        # motor axis behind the back end of the Y rod


def motor_axis(belt):
    """x of the motor shaft from the Y rod axis, and the plate top (the pulley hub sits on it, its teeth 8 mm higher)."""
    return (IDLER_X, BELTS[0] - 8) if belt == "A" else (B_X, BELTS[1] - 8)


def motor_mount(belt="A"):
    """Clamps the back end of the Y rod and holds a NEMA 17 under a plate, shaft up, with its pulley at the height
    of its belt. The idler for the other belt sits on the rod clamp. Belt A: back left. Belt B: back right
    (assembly.py mirrors it); its plate is 12 mm higher and its motor sits further out.
    Each belt runs: pen carriage, its Y carriage idler, its motor, across the back, the other side's idler on the
    rod clamp, the other Y carriage idler, pen carriage.

    Origin: the back end of the Y rod (the rod runs toward -y).
    """
    face, spacing, boss, length = NEMA
    mx, plate_top = motor_axis(belt)
    my = MOTOR_Y
    x0, x1, y0, y1 = mx - face / 2 - WALL, mx + face / 2 + WALL, my - face / 2 - WALL, my + face / 2 + WALL
    plate = box(x0, x1, y0, y1, plate_top - 6, plate_top)   # 6 mm: an M3 x 10 then goes 4 mm into the motor's 4.5 mm threads
    plate -= bore_z(boss + 1, 8, mx, my, plate_top - 3)
    for sx in (-1, 1):
        for sy in (-1, 1):
            plate -= bore_z(M3, 8, mx + sx * spacing / 2, my + sy * spacing / 2, plate_top - 3)
    floor = -ROD_Z                      # the column stands on the board
    walls = box(x0, x0 + WALL, y0, y1, floor, plate_top - 6) + box(x0, x1, y1 - WALL, y1, floor, plate_top - 6)
    clamp = box(min(-12, x0), 20, -20, y0, floor, 8) - bore_y(ROD + PRESS_H, 22, y=-10, tear=True)   # through: rod end flush at y = 0  # reaches the outer wall
    if belt == "A":
        other = idler_post(B_X, -10, BELTS[1], 8)      # belt B turns here, above the plate
    else:
        other = idler_post(IDLER_X, -14, BELTS[0], 8)  # belt A turns here, 5 mm in front of the raised plate
    # Feet on three sides (wood screws into the board): outer (2), inner back (1), front under the rod (2),
    # so belt tension cannot tip the tower
    feet = box(x0 - 12, x0, y0, y1, floor, floor + 4)
    feet += box(x1 - 4, x1 + 12, y1 - 14, y1, floor, floor + 4)
    feet += box(min(-12, x0), 20, -32, -20, floor, floor + 4)
    for x, y in ((x0 - 6, y0 + 8), (x0 - 6, y1 - 8), (x1 + 6, y1 - 7), (min(-12, x0) + 6, -26), (14, -26)):
        feet -= bore_z(4.5, 5, x, y, floor + 2)
    if belt == "A":   # Y home switch on the clamp's inner face: the left Y carriage's back face presses its roller
        for z in (-SW_HOLES / 2, SW_HOLES / 2):
            clamp -= bore_x(M3_TAP, 10, x=15, y=-20 + SWITCH[1] - SW_HOLE_IN, z=SW_TOP - SWITCH[0] / 2 + z)
    return plate + walls + clamp + other + feet


def idler_corner():
    """Front left; the right one is mirrored. Clamps the front end of the Y rod. (No idlers: the belts turn at the back.)

    Origin: the front end of the Y rod (the rod runs toward +y).
    """
    floor = -ROD_Z                      # the column stands on the board
    body = box(-12, 20, 0, 20, floor, 8) - bore_y(ROD + PRESS_H, 22, y=10, tear=True)   # through: rod end flush with the front face
    feet = box(-24, -12, 0, 20, floor, floor + 4) - bore_z(4.5, 5, -18, 10, floor + 2)
    return body + feet


# ---------- Base: the owner's 4 home MDF boards (no saw) ----------
# Two 455 x 445 mm boards at the back carry the frame and the book; two 480 x 330 mm boards at the front carry the idler
# corners, the electronics and (phase 2) the page turner. Printed straps join them across the seams.
BOARD_BACK = Y_ROD / 2 + MOTOR_Y + NEMA[0] / 2 + WALL + 14   # back edge: 14 mm behind the motor mounts
BACK_BOARD, FRONT_BOARD = (445.0, 455.0), (480.0, 330.0)      # each board: width (x), depth (y)
SEAM_Y = BOARD_BACK - BACK_BOARD[1]                           # the seam between the back and the front boards
STRAP_T = 4.0
PAGE = (210.0, 279.4)                                         # the owner's notebook page (2026-11-27)
BOOK_Y = SEAM_Y + 10 + PAGE[1] / 2    # book centre: the whole book lies on the back boards, 10 mm behind the seam


def board_strap():
    """Joins two boards across a seam (the seam runs along y, under the strap's middle). Four 4 x 20 mm wood screws,
    two in each board. Drill 2.5 mm pilots. Lies flat where nothing moves over it lower than the pen carriage."""
    plate = box(-30, 30, -20, 20, 0, STRAP_T)
    for x in (-20, 20):
        for y in (-10, 10):
            plate -= bore_z(4.5, STRAP_T + 1, x, y, STRAP_T / 2)
    return plate


def lift_horn():
    """The pen-lift arm: glue its hub to the SG90 horn. It swings 180 degrees and lifts the slider shelf up to 2 x LIFT_R.
    The arm runs along local -x; the hub face is at z = 0."""
    return horn_hub() + Pos(-LIFT_R / 2, 0, 2) * Box(LIFT_R, 5, 4) + Pos(-LIFT_R, 0, 2) * Cylinder(2.5, 4)


def fit_test():
    """Print this first. One 8 mm thick strip with every fit the machine uses, left to right:
    LM8UU bearing (press), 8 mm rod (press), pen grip (press), 6 mm pin (press), 6 mm pin (slide), M3 clearance,
    M3 self-tap, servo self-tap screw, a belt slot (fold a GT2 belt end into it), and two horizontal teardrop holes:
    LM8UU (press) and 8 mm rod (press). The carriages and corners print their bearing and rod holes this way, so test
    those fits in the horizontal holes."""
    holes = [LM8[0] + PRESS, ROD + PRESS, PEN_D + PRESS, GUIDE + PRESS, GUIDE + SLIDE, M3, M3_TAP, 2.2]
    x, body = 0.0, None
    for d in holes:
        x += d / 2 + 4
        cell = Pos(x, 0, 0) * Box(d + 8, d + 8, 8) - bore_z(d, 9, x=x)
        body = cell if body is None else body + cell
        x += d / 2 + 4
    x += 5
    body += Pos(x, 0, 0) * Box(10, 23, 8) - Pos(x, 0, 0) * Box(2.2, 15, 9)   # same slot as the belt clamps
    x += 5
    for d in (LM8[0] + PRESS_H, ROD + PRESS_H):   # horizontal teardrop holes, printed as in the carriages and corners
        x += d / 2 + 4
        body += box(x - d / 2 - 4, x + d / 2 + 4, -6, 6, -4, d + 4) - bore_y(d, 13, x=x, z=d / 2, tear=True)   # 12 mm deep
        x += d / 2 + 4
    return body


# ---------- Page turner (draft: test on the real notebook first) ----------
# Servos lie on their side with the shaft along +y, so they stay below the pen carriage (22 mm above the board).
# body length, width, height (without shaft), tab length, tab hole spacing, tab underside below the top face.
# The last value is typical, not measured: measure your servos before you print the cradles.
MG90S = (22.8, 12.2, 22.7, 32.5, 27.8, 6.8)
MG996R = (40.7, 19.7, 37.0, 54.0, 49.5, 10.5)


def servo_cradle(servo, base=2.0, wall=2.0, slot=0.0):
    """Holds a servo on its side: the body lies along x, its width is the height, the shaft points to +y.
    Screws to the base board through a flange behind it (two holes). Origin: on the board under the shaft face.
    Thin walls keep an MG90S cradle under 20 mm, below the pen carriage. With slot > 0 the flange is that much longer
    and its holes are slots: the cradle then slides away from the servo (a clamp moves in for a narrower page)."""
    length, width, height, tabs, holes, tab_y = servo
    top = base + wall + width + wall
    side = tabs / 2 + 1.5                      # behind the tabs the walls reach past them, so the tab screws grip PLA
    body = box(-length / 2 - wall, length / 2 + wall, -height, 0, 0, top) + box(-side, side, -height, -tab_y, 0, top)
    body -= box(-length / 2 - 0.2, length / 2 + 0.2, -height - 1, 0.1, base + wall - 0.2, base + wall + width + 0.2)
    # tab slot: the servo slides in from the shaft face until its tabs stop on the slot floor
    body -= box(-tabs / 2 - 0.2, tabs / 2 + 0.2, -tab_y, 0.1, base + wall - 0.2, base + wall + width + 0.2)
    for sx in (-1, 1):
        body -= bore_y(2.2, 10, x=sx * holes / 2, y=-tab_y - 5, z=base + wall + width / 2)  # self-tapping, behind the tabs
    flange = box(-side, side, -height - 12 - slot, -height, 0, 3.0)    # behind the servo, away from the book and the arm
    for sx in (-1, 1):
        x = sx * (side - 6)
        flange -= bore_z(4.5, 4.0, x, -height - 6, 1.5) + bore_z(4.5, 4.0, x, -height - 6 - slot, 1.5)
        if slot:
            flange -= box(x - 2.25, x + 2.25, -height - 6 - slot, -height - 6, -1, 4)
    body += flange
    return body


CLAMP_SLOT = 60.0     # clamp cradle slots: the clamps fit pages from 150 to 210 mm wide
MG996R_FIT = dict(base=1.5, wall=1.5)   # thinner: the cradle top stays 1 mm under the rub seat at the front of the travel


def shaft_z(servo, base=2.0, wall=2.0):
    """Height of the servo shaft above the board in its cradle."""
    return base + wall + servo[1] / 2


def horn_hub(d=7.0):
    """The part of an arm that fits on a servo horn: a disc with a centre screw hole. The centre screw alone does not
    stop it turning: glue the disc to the horn (or screw it to the horn's arm holes)."""
    return Cylinder(d, 4) - Cylinder(1.6, 5)


# Finger parts: the hub axis is local z (the servo shaft), the arm runs along local -x, local +y is "down"
# once placed (assembly.py places them with a Plane whose z is the shaft).

def lifter_finger():
    """Lifts the front-right corner of the book to bend the stack. The flat paddle always lies under the corner."""
    arm = horn_hub() + Pos(-35, 0, 0) * Box(70, 10, 4)
    return arm + Pos(-80, 4.25, 0) * Box(30, 1.5, 20)       # paddle at the bottom edge of the arm


def clamp_finger():
    """Presses the outer edge of a page flat while the machine writes. Glue a rubber foot under the pad."""
    arm = horn_hub() + Pos(-10, 0, 2) * Box(20, 4, 8)        # nothing below the hub face (z -2), so it clears the cradle
    return arm + Pos(-20, 3, 4) * Box(10, 2, 12)             # pad under the arm end


def page_arm():
    """Turns the sheet. The arm swings about the servo shaft at the staples; the finger at its end points along
    the shaft, into the book, and slides under the lifted corner. Print flat: 230 mm fits a 256 mm bed corner to corner."""
    arm = horn_hub(8) + Pos(-110, 0, 0) * Box(220, 8, 3)
    return arm + Pos(-218, 0, 22) * Box(4, 8, 44)


RUB_SEAT_X = 1.0      # rub servo seat centre, from the bracket origin (20 mm left of the pen)


def rub_bracket():
    """Bolts to the front face of the pen carriage plate (two M3 holes, left end). A beam runs forward, left of the
    pen slider, to an SG90 seat in front of the pen. The seat stays inside the carriage width, so the pen reaches
    the left page margin (x = -208) without the bracket hitting the front-left idler corner.
    The SG90 shaft points forward; its horn swings the rub lever down to the page, on its left side (away from the pen).
    Origin: on the plate face."""
    low = -(SG90[2] + 6) / 2     # the seat bottom: plate and beam reach it too, so the part prints flat with no support
    plate = box(-7, 2.5, -2, 2, low, 13) - bore_y(M3, 5, z=6) - bore_y(M3, 5, z=-6)   # 0.5 mm clear of the pen slider
    beam = box(-7, 1, -24.5, 0, low, 13)                                # passes 2 mm left of the pen slider
    seat = Pos(RUB_SEAT_X, -36.5, 0) * Box(SG90[1] + 6, 24, SG90[2] + 6)   # 1.5 mm left of the leaning pen's clamp
    seat -= Pos(RUB_SEAT_X, -38.1, 0) * Box(SG90[1] + 0.4, 23, SG90[0] + 0.4)   # open at the front: the servo slides in
    for z in (-SG90[2] / 2, SG90[2] / 2):   # its tabs stop on the front face: self-tapping screws through them
        seat -= bore_y(2.2, 8, x=RUB_SEAT_X, y=-44.5, z=z)
    return plate + beam + seat


def rub_lever():
    """On the SG90 horn. Its pad presses the top sheet; the carriage then moves toward the staples (the thumb rub).
    Glue a 15 x 15 mm piece of rubber (an eraser slice works) under the pad."""
    return horn_hub() + Pos(0, -20, 0) * Box(8, 40, 4) + Pos(0, -42, -3) * Box(18, 15, 4)


# ---------- Webcam holder (phase 2): printed 25 mm square tubes joined by printed spigots ----------
# The webcam is needed only for the page turner (line and margin check, one-sheet check), so it waits for phase 2.
# A post at the back edge of the base board and an arm to over the book centre. The tubes print lying flat.
# Each spigot goes 20 mm into a tube; two M3 x 10 screws go through the tube's side walls into the spigot walls.
CAM_T, CAM_WALL = 25.0, 1.8              # tube outside size and wall
CAM_IN = CAM_T - 2 * CAM_WALL            # tube inside size
CAM_Z = 430.0                            # arm underside above the board: the webcam hangs about 400 mm over the book
CAM_POST_Y = BOARD_BACK - CAM_T / 2 - 2  # post centre: 2 mm in from the back edge of the base
CAM_ARM = 250.0                          # arm tube length: the longest that fits the 256 mm bed
CAM_FOOT = 4.0                           # foot plate thickness
CAM_COLLAR = 3.0                         # joiner collar between the two post tubes
CAM_POST = (CAM_Z - CAM_FOOT - CAM_COLLAR) / 2   # each post tube


def cam_spigot():
    """A hollow square spigot, 20 mm long from z = 0, that goes into a tube end. Two M3 self-tap holes at 10 mm."""
    s = CAM_IN - PRESS
    return box(-s / 2, s / 2, -s / 2, s / 2, 0, 20) - box(-s / 2 + 3, s / 2 - 3, -s / 2 + 3, s / 2 - 3, -1, 21) \
        - bore_x(M3_TAP, s + 1, z=10)


def cam_tube(length):
    """A plain square tube along z, from z = 0, with M3 clearance holes through both x walls 10 mm from each end."""
    t = box(-CAM_T / 2, CAM_T / 2, -CAM_T / 2, CAM_T / 2, 0, length) - box(-CAM_IN / 2, CAM_IN / 2, -CAM_IN / 2, CAM_IN / 2, -1, length + 1)
    return t - bore_x(M3, CAM_T + 1, z=10) - bore_x(M3, CAM_T + 1, z=length - 10)


def cam_foot():
    """Screws to the base board (4 wood screws 4 x 12); the lower post tube goes on its spigot.
    The plate reaches forward (-y) only: its back edge is flush with the back edge of the base board."""
    back = CAM_T / 2 + 2
    plate = box(-40, 40, back - 80, back, 0, CAM_FOOT)
    for x in (-30, 30):
        for y in (back - 70, back - 10):
            plate -= bore_z(4.5, CAM_FOOT + 1, x, y, CAM_FOOT / 2)
    return plate + Pos(0, 0, CAM_FOOT) * cam_spigot()


def cam_joiner():
    """Joins the two post tubes: a spigot down, a collar, a spigot up."""
    return (Pos(0, 0, -20) * cam_spigot() + box(-CAM_T / 2, CAM_T / 2, -CAM_T / 2, CAM_T / 2, 0, CAM_COLLAR)
            + Pos(0, 0, CAM_COLLAR) * cam_spigot())


def cam_elbow():
    """Sits on the post: a hollow cube with a spigot down into the post and one forward (-y) into the arm."""
    cube = box(-CAM_T / 2, CAM_T / 2, -CAM_T / 2, CAM_T / 2, 0, CAM_T)
    cube -= box(-CAM_IN / 2, CAM_IN / 2, -CAM_IN / 2, CAM_IN / 2, CAM_WALL, CAM_T - CAM_WALL)
    return cube + Pos(0, 0, 0) * Rot(180, 0, 0) * cam_spigot() + Pos(0, -CAM_T / 2, CAM_T / 2) * Rot(90, 0, 0) * cam_spigot()


def cam_cap_length(book_y):
    """The cap closes the arm end; its centre is over the book centre."""
    return 2 * (CAM_POST_Y - CAM_T / 2 - CAM_ARM - book_y)


def cam_cap(book_y=None):
    """Closes the arm end. Its spigot points +y into the arm. Tie the webcam under it with 2 cable ties through the
    two slots, lens down. Origin: the face toward the arm, on the arm axis."""
    n = cam_cap_length(BOOK_Y if book_y is None else book_y)
    body = box(-CAM_T / 2, CAM_T / 2, -n, 0, -CAM_T / 2, CAM_T / 2)
    body -= box(-CAM_IN / 2, CAM_IN / 2, -n + CAM_WALL, -CAM_WALL, -CAM_IN / 2, CAM_IN / 2)
    for y in (-n / 2 - 15, -n / 2 + 15):                  # cable-tie slots through the top and bottom walls
        body -= box(-6, 6, y - 2, y + 2, -CAM_T, CAM_T)
    return body + Rot(-90, 0, 0) * cam_spigot()


PARTS = {"pen_carriage": pen_carriage, "pen_carriage_lower": pen_carriage_lower, "pen_slider": pen_slider, "y_carriage": y_carriage,
         "motor_mount": motor_mount, "motor_mount_b": lambda: motor_mount("B"), "idler_corner": idler_corner,
         "cradle_mg90s": lambda: servo_cradle(MG90S), "cradle_mg90s_slotted": lambda: servo_cradle(MG90S, slot=CLAMP_SLOT), "cradle_mg996r": lambda: servo_cradle(MG996R, **MG996R_FIT),
         "lifter_finger": lifter_finger, "clamp_finger": clamp_finger, "page_arm": page_arm,
         "rub_bracket": rub_bracket, "rub_lever": rub_lever,
         "belt_tensioner_a": belt_tensioner, "belt_tensioner_b": lambda: belt_tensioner("B"),
         "fit_test": fit_test, "board_strap": board_strap, "lift_horn": lift_horn, "cam_foot": cam_foot, "cam_tube_post": lambda: cam_tube(CAM_POST),
         "cam_joiner": cam_joiner, "cam_elbow": cam_elbow, "cam_tube_arm": lambda: cam_tube(CAM_ARM), "cam_cap": cam_cap}

def PHASES(right):
    """What to print, in order. Phase 1 makes the machine write. Phase 2 is the page turner and the webcam holder."""
    return {"first": [(1, "fit_test", fit_test)],
            # Phase 1 in five print batches (one plate each, 6 to 10 h). Print them in this order: batch a lets you test
            # the bearing and guide rod fits on the real carriage first.
            "phase1_a_pen_head": [(1, "pen_carriage", pen_carriage), (1, "pen_carriage_lower", pen_carriage_lower),
                                  (1, "pen_slider", pen_slider_print), (1, "lift_horn", lift_horn)],
            "phase1_b_y_carriages": [(1, "y_carriage_left", y_carriage), (1, "y_carriage_right", right(y_carriage)),
                                     (1, "belt_tensioner_a", belt_tensioner), (1, "belt_tensioner_b", lambda: belt_tensioner("B"))],
            # A folder name that ends in _light slices with light.json: these parts only hold the rod ends and the boards
            "phase1_c_corners_straps_light": [(1, "idler_corner_left", idler_corner), (1, "idler_corner_right", right(idler_corner)),
                                              (5, "board_strap", board_strap)],
            "phase1_d_motor_left": [(1, "motor_mount_left_belt_a", motor_mount)],
            "phase1_e_motor_right": [(1, "motor_mount_right_belt_b", right(lambda: motor_mount("B")))],
            "phase2_page_turner": [(1, "cradle_mg90s", PARTS["cradle_mg90s"]), (2, "cradle_mg90s_slotted", PARTS["cradle_mg90s_slotted"]), (1, "cradle_mg996r", PARTS["cradle_mg996r"]),
                                   (1, "lifter_finger", lifter_finger), (2, "clamp_finger", clamp_finger), (1, "page_arm", page_arm),
                                   (1, "rub_bracket", rub_bracket), (1, "rub_lever", rub_lever)],
            # Tubes lie flat; the cap stands on its closed end; the elbow stands on its down spigot (a little support).
            "phase2_webcam_holder": [(1, "cam_foot", cam_foot), (2, "cam_tube_post", lambda: Rot(0, 90, 0) * cam_tube(CAM_POST)),
                                     (1, "cam_joiner", lambda: Pos(0, 0, 20) * cam_joiner()),
                                     (1, "cam_elbow", lambda: Pos(0, 0, 20) * cam_elbow()),
                                     (1, "cam_tube_arm", lambda: Rot(0, 90, 0) * cam_tube(CAM_ARM)),
                                     (1, "cam_cap", lambda: Rot(90, 0, 0) * cam_cap())]}


# Every screw, bolt, nut and washer the build uses, by BOM name: (pieces per pack, {use: count}).
# check.py compares these with BOM.csv: each BOM row must hold the total plus at least one spare.
BOARD_HOLES = 12      # Uno R3, Uno Q and XL4015: 4 holes each. Each board stands on two M3 nuts per hole (4.8 mm)
FASTENERS = {
    "M3 x 10 mm button-head": (25, {"motors, 4 each": 8, "rub bracket": 2, "webcam holder spigots, 2 each": 12}),
    "M3 x 16 mm button-head": (25, {"boards, down into the base board": BOARD_HOLES, "pen carriage lower part": 2,
                                     "home switches, 2 each": 4}),
    "M3 x 25 mm button-head": (25, {"idlers": 6, "pen clamp": 1, "belt tensioners": 2}),
    "M3 nuts": (25, {"pen clamp": 1, "under the boards, 2 per hole": 2 * BOARD_HOLES}),
    "M3 washers": (25, {"idlers, one under and one over each": 12}),
    "Wood screws, 4 x 20 mm": (100, {"motor mount feet": 10, "idler corner feet": 2, "board straps, 4 each": 20,
                                     "servo cradle flanges": 8, "webcam holder foot": 4}),
}


def screw_checks():
    """Each screw reaches far enough and its tip stays inside the part or the MDF it goes into."""
    plate = 6
    assert 10 - plate <= NEMA_HOLE, "M3 x 10 bottoms out in the motor"
    assert 10 < 25 - IDLER_H < 18 - 0.5, "M3 x 25 at an idler: too short, or longer than the post hole"
    web = -H / 2 - (ARMS[1] - 2.5)
    assert 6 <= 16 - web <= 13 - 1, "M3 x 16 at the pen carriage lower part: too short, or past its 13 mm hole"
    assert GUIDE_L >= ARMS[0] - ARMS[1] + ARM_T, "the guide pins are shorter than the two arms apart"
    assert ROD_Z + ARMS[1] - ARM_T / 2 >= BOOK_T + 3, "the lower guide arm does not clear the thickest book"
    assert ROD_Z + SLIDER_LOW + TRAVEL - PEN_DROP >= BOOK_T + 3, "the pen does not lift 3 mm over the thickest book"
    assert 2 * LIFT_R >= TRAVEL, "the lift horn is too short for the slider travel"
    assert 4 <= 16 - SWITCH[2] <= 10 - 1, "M3 x 16 at a home switch: too short, or past its 10 mm pilot"
    assert 16 - 1.6 - 2 * 2.4 < MDF, "M3 x 16 at a board comes out under the base board"
    for plate in (4, 3.0, STRAP_T, CAM_FOOT):            # corner feet, cradle flanges, straps, webcam foot
        assert 20 - plate < MDF, "4 x 20 wood screw comes out under the base board"
        assert 20 - plate >= 12, "4 x 20 wood screw goes less than 12 mm into the board"
    assert 10 - CAM_WALL > 3, "M3 x 10 at a webcam spigot: too short to pass the 3 mm spigot wall"
    assert max(CAM_POST, CAM_ARM) <= 250, "a webcam holder tube does not fit the 256 mm bed"


if __name__ == "__main__":
    screw_checks()
    OUT.mkdir(exist_ok=True)
    for name, make in PARTS.items():
        part = make()
        assert part.is_valid, f"{name}: the solid is not valid"
        assert len(part.solids()) == 1, f"{name}: {len(part.solids())} separate pieces, not one"
        export_step(part, OUT / f"{name}.step")
        export_stl(part, OUT / f"{name}.stl")
        bb = part.bounding_box()
        print(f"{name:14} {bb.size.X:6.1f} x {bb.size.Y:6.1f} x {bb.size.Z:6.1f} mm, volume {part.volume / 1000:6.1f} cm3")
    # Print phases. Each phase adds parts and changes no part of an earlier phase: every later part bolts to holes that
    # the earlier parts or the base board already have. Right-hand parts are mirrored. Profiles: hardware/slicer/.
    from build123d import Plane, mirror
    right = lambda make: lambda: mirror(make(), Plane.YZ)
    for folder, items in PHASES(right).items():
        d = OUT / "print" / folder
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*.stl"):
            f.unlink()                             # keep the sliced files: only the STLs are made again
        for n, name, make in items:
            export_stl(make(), d / f"{n}x_{name}.stl")
        print(f"print/{folder}: {sum(n for n, _, _ in items)} parts")
