#!/usr/bin/env python3
"""Headless PyMOL scene for Figure 1b (compartment-colored 1AHG dimer).

Run with: pymol -cq code/fig1b_scene.py
The orchestrator (code/render_fig1_compartments.py) writes the JSON config
pointed to by $FIG1B_CONFIG and the two pre-transformed PDB files.

Color convention (Okabe-Ito):
    interface core  #D55E00  vermillion
    interface rim   #E69F00  orange
    monomer core    #0072B2  blue
    surface         #BBBBBB  light grey

The PDB stores its compartment code in the B-factor field:
    1 = monomer core, 2 = surface, 3 = interface rim, 4 = interface core
(checked against results/interface_classification.tsv). Monomer-core atoms
inherit the color of the nearest non-core atom in the same chain so that
interior atoms do not paint the molecular surface."""
import json
import os

import numpy as np
from scipy.spatial import cKDTree
from pymol import cmd

CFG = json.load(open(os.environ["FIG1B_CONFIG"]))

OKABE = {
    "ic_core": [0.835294, 0.368627, 0.0],      # #D55E00
    "ic_rim":  [0.901961, 0.623529, 0.0],      # #E69F00
    "mc_blue": [0.0, 0.447059, 0.698039],      # #0072B2 (buried, never shown)
    "sf_grey": [0.733333, 0.733333, 0.733333],  # #BBBBBB
}


def ranges_expr(ids):
    """Compact PyMOL 'index' selection from a list of 1-based atom indices."""
    ids = sorted(set(int(i) for i in ids))
    out = []
    start = prev = ids[0]
    for i in ids[1:]:
        if i == prev + 1:
            prev = i
        else:
            out.append((start, prev))
            start = prev = i
    out.append((start, prev))
    return " or ".join(
        (f"index {a}-{b}" if a != b else f"index {a}") for a, b in out
    )


def recolor_by_nearest_exposed(obj):
    """Colour exposed atoms by B code; make interior atoms borrow that colour."""
    model = cmd.get_model(obj)
    coords = np.array([a.coord for a in model.atom], dtype=float)
    b = np.array([a.b for a in model.atom], dtype=float)
    chain = np.array([a.chain for a in model.atom])
    idx = np.array([a.index for a in model.atom], dtype=int)
    exposed = b > 1.5

    names = ["sf_grey", "ic_rim", "ic_core"]
    buckets = {n: [] for n in names}
    for ch in np.unique(chain):
        mask = chain == ch
        ei = np.where(mask & exposed)[0]
        ii = np.where(mask & ~exposed)[0]
        if len(ei) == 0 or len(ii) == 0:
            continue
        tree = cKDTree(coords[ei])
        _, nn = tree.query(coords[ii])
        tb = b[ei[nn]]
        target = np.where(tb < 2.5, "sf_grey",
                          np.where(tb < 3.5, "ic_rim", "ic_core"))
        for name in names:
            buckets[name].extend(idx[ii[target == name]].tolist())

    # Exposed atoms: actual B-factor code.
    cmd.color("sf_grey", f"{obj} and b > 1.5 and b < 2.5")
    cmd.color("ic_rim", f"{obj} and b > 2.5 and b < 3.5")
    cmd.color("ic_core", f"{obj} and b > 3.5")
    # Interior atoms: nearest exposed colour (so blue never reaches a surface).
    for name, ids in buckets.items():
        if ids:
            cmd.color(name, f"{obj} and ({ranges_expr(ids)})")
    print(f"[fig1b] {obj}: exposed={int(exposed.sum())} interior={int((~exposed).sum())}")


cmd.reinitialize()
cmd.bg_color("white")
cmd.set("ray_opaque_background", 1)
cmd.set("orthoscopic", 1)
cmd.set("field_of_view", 20.0)
cmd.set("surface_quality", CFG["quality"])
cmd.set("solvent_radius", 1.4)
cmd.set("surface_smooth_edges", 1)
cmd.set("two_sided_lighting", 1)
cmd.set("ambient", 0.30)
cmd.set("direct", 0.55)
cmd.set("specular", 0.12)
cmd.set("shininess", 15)
cmd.set("ray_shadows", 0)
cmd.set("depth_cue", 0)
cmd.set("fog", 0)
cmd.set("antialias", 1)
cmd.set("ray_trace_mode", 0)

for name, rgb in OKABE.items():
    cmd.set_color(name, rgb)

cmd.load(CFG["closed_pdb"], "closed")
cmd.load(CFG["open_pdb"], "open")

# Recolour before surfaces are built, so every surface vertex sees the final
# atom colour.
recolor_by_nearest_exposed("closed")
recolor_by_nearest_exposed("open")

cmd.hide("everything")
cmd.show("surface", "closed")
cmd.show("surface", "open")

# Fixed camera for both panels; scale is measured from two 20-A markers that
# lie in the z = 0 image plane.
cmd.set_view(CFG["view"])

# 1) calibration frame (fast, surfaces disabled)
cmd.disable("closed")
cmd.disable("open")
p1, p2 = CFG["cal_pos"]
cmd.pseudoatom("cal1", pos=p1)
cmd.pseudoatom("cal2", pos=p2)
cmd.show("spheres", "cal1 or cal2")
cmd.set("sphere_scale", 0.5)
cmd.color("red", "cal1")
cmd.color("blue", "cal2")
cmd.png(CFG["calib_png"], width=CFG["width"], height=CFG["height"], ray=0)
cmd.delete("cal1")
cmd.delete("cal2")

# 2) final ray-traced frame
cmd.enable("closed")
cmd.enable("open")
cmd.png(CFG["raw_png"], width=CFG["width"], height=CFG["height"], ray=CFG["ray"])
print("[fig1b] wrote", CFG["raw_png"])
