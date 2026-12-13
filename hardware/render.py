"""Colour pictures of the whole machine: printed parts and bought parts, gantry at the centre of its travel.

Run from hardware/: uv run --no-project --python 3.12 --with build123d --with pyvista python render.py
It writes out/render_front.png, out/render_top.png and out/render_side.png. Bought parts are plain shapes, as in assembly.py.
"""
from build123d import Box, Cylinder, Pos

import assembly as a
import parts as p

PRINTED = "#e8742c"     # orange PLA
COLOURS = [             # first match in the part name wins
    ("riser", "#c9a46b"), ("base_board", "#d8b98a"), ("webcam_post", "#c9a46b"), ("webcam_arm", "#c9a46b"),
    ("open_book", "#f4f1e8"), ("rod", "#b8bcc2"), ("guide", "#b8bcc2"), ("belt", "#202020"),
    ("pulley", "#9aa0a6"), ("idler", "#9aa0a6"), ("motor_", "#2b2b2b"), ("servo", "#2d5fb3"),
    ("horn", "#f2f2f2"), ("pen", "#1f3fa8"), ("uno", "#1b7f8c"), ("xl4015", "#2c6e3f"),
    ("breadboard", "#f0f0f0"), ("webcam", "#111111"),
]
PRINTED_NAMES = ("pen_carriage", "pen_slider", "y_carriage", "motor_mount", "idler_corner", "tensioner",
                 "rub_bracket", "rub_lever", "cradle", "finger", "page_arm")


def colour(name):
    if any(k in name for k in PRINTED_NAMES):
        return PRINTED
    return next(c for key, c in COLOURS if key in name)


def shapes():
    out = {**a.frame(), **a.gantry(0.0, 0.0), **a.belts(0.0, 0.0)}
    rz = p.ROD_Z
    for s in (-1, 1):   # the two 6 mm pen guide rods, 50 mm long
        out[f"guide_{s}"] = Pos(s * p.GUIDE_X, p.PEN_Y, rz + sum(p.ARMS) / 2) * Cylinder(p.GUIDE / 2, 50)
    out["webcam"] = Pos(0, a.BOOK_Y, a.WEBCAM_Z - 15) * Box(70, 30, 30)   # tied under the arm end, lens down
    return out


if __name__ == "__main__":
    import numpy as np
    import pyvista as pv

    plot = pv.Plotter(off_screen=True, window_size=(1800, 1300))
    plot.set_background("white")
    for name, shape in shapes().items():
        verts, tris = shape.tessellate(0.2, 0.3)
        mesh = pv.PolyData(np.array([(v.X, v.Y, v.Z) for v in verts]),
                           np.hstack([[3, *t] for t in tris]))
        plot.add_mesh(mesh, color=colour(name), smooth_shading=False, specular=0.2)
    plot.enable_ssao() if hasattr(plot, "enable_ssao") else None
    views = {"front": [(-700, -900, 650), (0, 0, 80), (0, 0, 1)],
             "top": [(0, -60, 1300), (0, -60, 0), (0, 1, 0)],
             "side": [(1200, -250, 450), (0, 0, 150), (0, 0, 1)]}
    plot.show(auto_close=False)
    for view, cam in views.items():
        plot.camera_position = cam
        plot.reset_camera()          # keep the direction, fit everything (the webcam post too)
        plot.camera.zoom(1.25)
        plot.render()
        plot.screenshot(p.OUT / f"render_{view}.png")
        print(f"out/render_{view}.png")
