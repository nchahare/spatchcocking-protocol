"""Map image intensity at several depths through the wall, one map per layer.

A map describes one surface, so by default the intensity next to it is averaged
over a single layer (measure.py: depth_um). For a thick wall, the same surface
and the same dorsal points can carry one field per depth window instead: step
along the surface normal into the tissue, average the image over each window,
and unwrap once. Every layer then lands on the same grid.

Needs the outputs of the protocol up to the dorsal points: the reference surface
with its fields (measure.py) and the dorsal points (pick_dorsal_points.py).
Writes, in the results folder of the sample, without changing anything else:
    depth_layers.csv   the map, one column per channel and window
    depth_layers.png   one row per channel, one panel per window

Run from the working directory: python scripts/depth_layers.py
"""
import sys
sys.path.insert(0, "protocol")  # where sample.py lives

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import map_coordinates  # noqa: E402
from vedo import Mesh  # noqa: E402

from spatchcocking import api, io  # noqa: E402
from spatchcocking.fields import outward_normals  # noqa: E402
from spatchcocking.plotting import grid_map  # noqa: E402
from sample import *  # noqa: E402,F403

# Depth settings.
WINDOWS = [(0, 20), (20, 40), (40, 60)]  # micrometers into the tissue from the surface;
                                         # keep the deepest under the wall thickness
DIRECTION = "in"                         # "in": into the tissue; "out": away from it
N_SAMPLES = 4                            # depths averaged per window, evenly spaced
COLORMAPS = {"DAPI": "Blues", "pHH3": "Reds"}  # per channel; others use "viridis"

if not IMAGE:
    raise SystemExit("sample.py has no IMAGE: there is no intensity to map")

mesh = Mesh(f"{RESULTS}/reference_surface_fields.vtk")
anchors = io.load_anchors(f"{RESULTS}/reference_surface-anchors.json", mesh)

# Sample each window along the normal, as measure.py samples its single layer.
verts = np.asarray(mesh.vertices, dtype=float)
step = outward_normals(mesh) * (-1.0 if DIRECTION == "in" else 1.0)
spacing = np.asarray(IMAGE_VOXEL, dtype=float)
layers = mesh.clone()
names = {}
for channel in CHANNELS:
    volume, _ = io.load_stack(IMAGE, IMAGE_VOXEL, channel=CHANNELS.index(channel))
    names[channel] = []
    for a, b in WINDOWS:
        depths = np.linspace(a + (b - a) / N_SAMPLES, b, N_SAMPLES)  # (a, b]
        values = np.mean([map_coordinates(volume, ((verts + step * d) / spacing).T,
                                          order=1, mode="nearest") for d in depths], axis=0)
        name = f"{channel}_{a}-{b}um"
        layers.pointdata[name] = values
        names[channel].append(name)
        print(f"{name:16s} mean {values.mean():7.1f}")

# Unwrap once, with the sample's own dorsal points, as unwrap.py does.
straight, _ = api.project(layers, anchors["axis"], anchors["stations"], anchors["directions"])
flat = api.unwrap(straight)
flat.to_csv(f"{RESULTS}/depth_layers.csv", index=False)

# One row per channel, one panel per window, one color scale per channel.
fig, axes = plt.subplots(len(CHANNELS), len(WINDOWS), squeeze=False,
                         figsize=(3.0 * len(WINDOWS), 4.0 * len(CHANNELS)),
                         constrained_layout=True)
for row, channel in zip(axes, CHANNELS):
    vmax = np.percentile(flat[names[channel]].to_numpy(), 99)
    for ax, name, (a, b) in zip(row, names[channel], WINDOWS):
        image, extent = grid_map(flat["norm_height"], flat["angle_degrees"], flat[name])
        im = ax.imshow(image.T, extent=[extent[2], extent[3], extent[0], extent[1]],
                       origin="lower", aspect="auto", vmin=0, vmax=vmax,
                       cmap=COLORMAPS.get(channel, "viridis"))
        ax.set_title(f"{channel}, {a}-{b} µm {'into' if DIRECTION == 'in' else 'out of'} the wall",
                     fontsize=9)
        ax.set_xticks([-180, -90, 0, 90, 180])
        ax.set_xticklabels(["V", "", "D", "", "V"])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["C", "R"])
    fig.colorbar(im, ax=row, shrink=0.8, label=f"{channel} intensity (a.u.)")
fig.savefig(f"{RESULTS}/depth_layers.png", dpi=200)
print("saved", f"{RESULTS}/depth_layers.csv", "and", f"{RESULTS}/depth_layers.png")
plt.show()
