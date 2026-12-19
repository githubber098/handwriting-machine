"""The printed parts as text-to-cad models (the `cad` skill): each one opens in the cad viewer and gets its checks.

The geometry stays in parts.py; this file only wraps it. Run from hardware/:
    cad server start
    PYTHONPATH=. cad run models.py
Then check each part for FDM printing on the P1S (256 x 256 x 256 mm bed, 0.4 mm nozzle):
    cad model dfm <id> --process printing --technology fdm --material pla --build-volume 256x256x256
check.py runs that check on every part and prints one line per part.
"""
from build123d import Pos, Rot
from cad import model

import parts as p


def _pla(shape, name):
    shape.label = name
    return shape


@model
def pen_carriage():
    return _pla(p.pen_carriage(), "pen_carriage")


@model
def pen_carriage_lower():
    return _pla(p.pen_carriage_lower(), "pen_carriage_lower")


@model
def pen_slider():
    return _pla(p.pen_slider_print(), "pen_slider")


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
def cradle_mg90s():
    return _pla(p.servo_cradle(p.MG90S), "cradle_mg90s")


@model
def cradle_mg90s_slotted():
    return _pla(p.servo_cradle(p.MG90S, slot=p.CLAMP_SLOT), "cradle_mg90s_slotted")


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


@model
def board_strap():
    return _pla(p.board_strap(), "board_strap")


@model
def lift_horn():
    return _pla(p.lift_horn(), "lift_horn")


@model
def cam_foot():
    return _pla(p.cam_foot(), "cam_foot")


@model
def cam_tube_post():
    return _pla(Rot(0, 90, 0) * p.cam_tube(p.CAM_POST), "cam_tube_post")


@model
def cam_joiner():
    return _pla(Pos(0, 0, 20) * p.cam_joiner(), "cam_joiner")


@model
def cam_elbow():
    return _pla(Pos(0, 0, 20) * p.cam_elbow(), "cam_elbow")


@model
def cam_tube_arm():
    return _pla(Rot(0, 90, 0) * p.cam_tube(p.CAM_ARM), "cam_tube_arm")


@model
def cam_cap():
    return _pla(Rot(90, 0, 0) * p.cam_cap(), "cam_cap")


ALL = [pen_carriage, pen_carriage_lower, pen_slider, y_carriage, motor_mount_a, motor_mount_b, idler_corner, belt_tensioner_a,
       belt_tensioner_b, cradle_mg90s, cradle_mg90s_slotted, cradle_mg996r,
       lifter_finger, clamp_finger, page_arm, rub_bracket, rub_lever, fit_test, board_strap, lift_horn,
       cam_foot, cam_tube_post, cam_joiner, cam_elbow, cam_tube_arm, cam_cap]

if __name__ == "__main__":
    for m in ALL:
        m()
