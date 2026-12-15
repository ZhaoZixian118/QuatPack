#!/usr/bin/env python3
"""Render the two Figure 8b structure cards with headless PyMOL.

Outputs (consumed by 85_build_fig5_af3_closed_loop.py):
  assets/_5b_9kjt.png  - 9KJT trimer, experimental CIF (data/pdb/9KJT.cif)
  assets/_5b_1zbh.png  - 1ZBH tetramer, protein-only relaxed pose
                         (results/relaxed_poses/1ZBH_wt.pdb)

Run from the repository root:
  pymol -cq code/render_5b_assets.py

PyMOL treats ``z`` (and a few other single letters) as reserved keywords and
renames an object loaded as ``z`` to ``z_``; later selections on ``z`` then
fail. Object names below are therefore explicit and non-reserved."""
from pathlib import Path

from pymol import cmd

TOPIC_ROOT = Path(__file__).resolve().parent.parent
ASSETS = TOPIC_ROOT / "assets"
CIF_9KJT = Path(os.environ.get("QUATPACK_9KJT_CIF", str(TOPIC_ROOT / "data" / "pdb" / "9KJT.cif")))
POSE_1ZBH = Path(os.environ.get("QUATPACK_1ZBH_POSE", str(TOPIC_ROOT / "results" / "relaxed_poses" / "1ZBH_wt.pdb")))


def studio() -> None:
    """Lighting and palette identical to code/pymol_style.pml."""
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 0)
    cmd.set("antialias", 2)
    cmd.set("orthoscopic", 1)
    cmd.set("depth_cue", 0)
    cmd.set("ray_trace_mode", 0)          # smooth surface, no outline pass
    cmd.set("ambient_occlusion_mode", 1)
    cmd.set("ambient_occlusion_scale", 14.0)
    cmd.set("ambient", 0.42)
    cmd.set("direct", 0.55)
    cmd.set("reflect", 0.15)
    cmd.set("specular", 0.12)
    cmd.set("shininess", 15)
    cmd.set("ray_shadow", 0)
    cmd.set("surface_quality", 1)
    cmd.set("solvent_radius", 1.4)
    for name, rgb in [
        ("col_surface", [0.886, 0.910, 0.941]),
        ("col_core", [0.851, 0.373, 0.349]),
        ("col_rim", [0.902, 0.624, 0.000]),
        ("col_partner", [0.169, 0.424, 0.690]),
        ("col_soluble", [0.165, 0.616, 0.561]),
        ("col_purple", [0.404, 0.318, 0.643]),
        ("col_sky", [0.420, 0.663, 0.812]),
    ]:
        cmd.set_color(name, rgb)


def _render(obj: str, out_png: Path, palette: list[str]) -> None:
    cmd.hide("everything")
    cmd.show("surface", obj)
    for i, ch in enumerate(cmd.get_chains(obj)):
        if cmd.count_atoms(f"{obj} and chain '{ch}'") > 0:
            cmd.color(palette[i % len(palette)], f"{obj} and chain '{ch}'")
    cmd.orient(obj)
    cmd.zoom(obj, buffer=2.0)
    cmd.ray(1200, 1200)
    cmd.png(str(out_png), dpi=600)
    print(f"[OK] {out_png.name}: chains={cmd.get_chains(obj)} "
          f"atoms={cmd.count_atoms(obj)}")


def render_9kjt() -> None:
    studio()
    cmd.set("cif_use_auth", 1)
    cmd.load(str(CIF_9KJT), "obj_9kjt")
    cmd.remove("not polymer.protein")
    _render("obj_9kjt", ASSETS / "_5b_9kjt.png",
            ["col_partner", "col_rim", "col_soluble"])


def render_1zbh() -> None:
    studio()
    cmd.load(str(POSE_1ZBH), "obj_1zbh")
    cmd.remove("not polymer.protein")
    _render("obj_1zbh", ASSETS / "_5b_1zbh.png",
            ["col_partner", "col_rim", "col_soluble", "col_purple"])


if __name__ == "__main__":
    ASSETS.mkdir(parents=True, exist_ok=True)
    render_9kjt()
    render_1zbh()
    print("[DONE] Figure 5b structure cards rendered.")
