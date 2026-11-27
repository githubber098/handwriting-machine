"""Draw every part from two angles into hardware/out/preview.png, for a check by eye."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from parts import OUT, PARTS

fig = plt.figure(figsize=(14, 6 * len(PARTS) / 2.2))
for i, (name, make) in enumerate(PARTS.items()):
    verts, tris = make().tessellate(0.2)
    pts = [[(v.X, v.Y, v.Z) for v in (verts[a], verts[b], verts[c])] for a, b, c in tris]
    for j, (elev, azim) in enumerate(((28, -55), (-25, 125))):
        ax = fig.add_subplot(len(PARTS), 2, 2 * i + j + 1, projection="3d")
        ax.add_collection3d(Poly3DCollection(pts, facecolor="#9fb4d8", edgecolor="#33415c", linewidths=0.08))
        xs, ys, zs = zip(*[p for t in pts for p in t])
        r = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)) / 2
        cx, cy, cz = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2, (max(zs) + min(zs)) / 2
        ax.set_xlim(cx - r, cx + r); ax.set_ylim(cy - r, cy + r); ax.set_zlim(cz - r, cz + r)
        ax.view_init(elev, azim); ax.set_axis_off()
        ax.set_title(name if j == 0 else name + " (from below)", fontsize=9)
plt.tight_layout()
plt.savefig(OUT / "preview.png", dpi=90)
