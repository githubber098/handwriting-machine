"""The printed parts as text-to-cad models (the `cad` skill): each one opens in the cad viewer and gets its checks.

The geometry stays in parts.py; this file only wraps it. Run from hardware/:
    cad server start
    PYTHONPATH=. cad run models.py
Then check each part for FDM printing on the P1S (256 x 256 x 256 mm bed, 0.4 mm nozzle):
    cad model dfm <id> --process printing --technology fdm --material pla --build-volume 256x256x256
check.py runs that check on every part and prints one line per part.
"""
from cad import model

import parts as p


def _pla(shape, name):
    shape.label = name
    return shape


@model
def pen_carriage():
    return _pla(p.pen_carriage(), "pen_carriage")


@model
def pen_slider():
    return _pla(p.pen_slider(), "pen_slider")


@model
def y_carriage():
    return _pla(p.y_carriage(), "y_carriage")


@model
def motor_mount_a():
    return _pla(p.motor_mount("A"), "motor_mount_a")


@model
def motor_mount_b():
    return _pla(p.motor_mount("B"), "motor_mount_b")


@model
def idler_corner():
    return _pla(p.idler_corner(), "idler_corner")


@model
def belt_tensioner_a():
    return _pla(p.belt_tensioner("A"), "belt_tensioner_a")


@model
def belt_tensioner_b():
    return _pla(p.belt_tensioner("B"), "belt_tensioner_b")


@model
def mast_foot():
    return _pla(p.mast_foot(), "mast_foot")


@model
def arm_elbow():
    return _pla(p.arm_elbow(), "arm_elbow")


@model
def camera_plate():
    return _pla(p.camera_plate(), "camera_plate")


@model
def board_standoff():
    return _pla(p.board_standoff(), "board_standoff")


@model
def cradle_mg90s():
    return _pla(p.servo_cradle(p.MG90S), "cradle_mg90s")


@model
def cradle_mg996r():
    return _pla(p.servo_cradle(p.MG996R, **p.MG996R_FIT), "cradle_mg996r")


@model
def lifter_finger():
    return _pla(p.lifter_finger(), "lifter_finger")


@model
def clamp_finger():
    return _pla(p.clamp_finger(), "clamp_finger")


@model
def page_arm():
    return _pla(p.page_arm(), "page_arm")


@model
def rub_bracket():
    return _pla(p.rub_bracket(), "rub_bracket")


@model
def rub_lever():
    return _pla(p.rub_lever(), "rub_lever")


@model
def fit_test():
    return _pla(p.fit_test(), "fit_test")


ALL = [pen_carriage, pen_slider, y_carriage, motor_mount_a, motor_mount_b, idler_corner, belt_tensioner_a,
       belt_tensioner_b, mast_foot, arm_elbow, camera_plate, board_standoff, cradle_mg90s, cradle_mg996r,
       lifter_finger, clamp_finger, page_arm, rub_bracket, rub_lever, fit_test]

if __name__ == "__main__":
    for m in ALL:
        m()
