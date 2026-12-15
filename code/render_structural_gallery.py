#!/usr/bin/env python3
"""Render Figure 6 assets: cross-oligomer structural gallery and atomic comparison.

Headless PyMOL renders matching code/render_5b_assets.py lighting and the
standard palette. Outputs (600 dpi, transparent background):
  assets/_gallery_5vr6_dimer.png       - C2 homodimer, interface-core polarity
  assets/_gallery_3u1k_trimer.png      - C3 ring homotrimer, interface-core polarity
  assets/_gallery_4d1n_tetramer.png    - D2 homotetramer, interface-core polarity
  assets/_atomic_139l_assembly.png     - 139L assembly-conditioned design
  assets/_atomic_139l_single.png       - 139L single-chain design

Run from the repository root:
  pymol -cq code/render_structural_gallery.py"""
from __future__ import annotations

import csv
import os
from pathlib import Path

from pymol import cmd

TOPIC_ROOT = Path(__file__).resolve().parent.parent
ASSETS = Path(os.environ.get("QUATPACK_ASSETS_DIR", str(TOPIC_ROOT / "assets")))
WT_DIR = Path(os.environ.get("QUATPACK_WT_DIR", str(TOPIC_ROOT / "results" / "relaxed_poses_wt")))
DESIGN_DIR = Path(os.environ.get("QUATPACK_DESIGN_DIR", str(TOPIC_ROOT / "results" / "relaxed_poses_sample")))
RES_TABLES_DIR = Path(os.environ.get("QUATPACK_RES_TABLES_DIR", str(TOPIC_ROOT / "results")))

IFACE_TSV = RES_TABLES_DIR / "interface_classification.tsv"
POL_TSV = RES_TABLES_DIR / "polarity_per_residue.tsv"

RESN_HYDRO = "ALA+VAL+ILE+LEU+MET+PHE+TRP+PRO+TYR"
RESN_CHARGED = "ASP+GLU+LYS+ARG"


def studio() -> None:
    """Identical studio AO lighting and palette to code/render_5b_assets.py."""
    cmd.reinitialize()
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 0)
    cmd.set("antialias", 2)
    cmd.set("orthoscopic", 1)
    cmd.set("depth_cue", 0)
    cmd.set("ray_trace_mode", 0)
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
    cmd.set("transparency_mode", 2)
    cmd.set("stick_radius", 0.18)
    cmd.set("sphere_scale", 0.72)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)

    for name, rgb in [
        ("col_surface",   [0.886, 0.910, 0.941]),
        ("col_core",      [0.851, 0.373, 0.349]),
        ("col_core_deep", [0.651, 0.204, 0.180]),
        ("col_rim",       [0.902, 0.624, 0.000]),
        ("col_partner",   [0.169, 0.424, 0.690]),
        ("col_soluble",   [0.165, 0.616, 0.561]),
        ("col_purple",    [0.404, 0.318, 0.643]),
        ("col_sky",       [0.420, 0.663, 0.812]),
        ("col_ink",       [0.122, 0.161, 0.200]),
    ]:
        cmd.set_color(name, rgb)


def load_core_and_delta(pdb_id: str, assembly_id: int, model: str = "proteinmpnn"):
    core_map: dict[str, set[int]] = {}
    if IFACE_TSV.is_file():
        with open(IFACE_TSV, newline="") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                if row["pdb"] == pdb_id and int(row["assembly_id"]) == assembly_id and row["compartment"] == "interface_core":
                    core_map.setdefault(row["auth_chain"], set()).add(int(row["auth_seq"]))

    delta_map: dict[tuple[str, int], float] = {}
    if POL_TSV.is_file():
        with open(POL_TSV, newline="") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                if row["pdb"] == pdb_id and int(row["assembly_id"]) == assembly_id and row["model"] == model and row["compartment"] == "interface_core":
                    delta_map[(row["chain"], int(row["resnum"]))] = float(row["delta"])
    return core_map, delta_map


def render_gallery_card(pdb_id: str, assembly_id: int, out_png: Path, partner_palette: list[str], hotspot_res_A: list[int], rot_xyz=(0.0, 0.0, 0.0), res_px: int = 1600) -> None:
    studio()
    pdb_path = WT_DIR / f"{pdb_id}_wt.pdb"
    if not pdb_path.is_file():
        raise FileNotFoundError(f"Missing WT pose: {pdb_path}")

    obj_name = f"obj_{pdb_id.lower()}"
    cmd.load(str(pdb_path), obj_name)
    cmd.remove("not polymer.protein")
    cmd.hide("everything")

    core_map, delta_map = load_core_and_delta(pdb_id, assembly_id, model="proteinmpnn")
    chains = [c for c in cmd.get_chains(obj_name) if cmd.count_atoms(f"{obj_name} and chain '{c}'") > 0]

    cmd.create("focal_chain", f"{obj_name} and chain '{chains[0]}'")
    cmd.create("partner_chains", f"{obj_name} and not chain '{chains[0]}'")
    cmd.delete(obj_name)

    cmd.show("surface", "partner_chains")
    for idx, ch in enumerate(chains[1:]):
        cmd.color(partner_palette[idx % len(partner_palette)], f"partner_chains and chain '{ch}'")
    cmd.set("transparency", 0.72, "partner_chains")

    cmd.show("surface", "focal_chain")
    cmd.color("col_surface", "focal_chain")

    core_A = sorted(core_map.get(chains[0], set()))
    if core_A:
        resi_expr = "+".join(str(r) for r in core_A)
        cmd.select("sel_core_A", f"focal_chain and resi {resi_expr}")
        cmd.alter("focal_chain", "b=0.0")
        for r in core_A:
            val = delta_map.get((chains[0], r), 0.0)
            cmd.alter(f"focal_chain and resi {r}", f"b={val:.3f}")
        cmd.spectrum("b", "col_core_deep col_core col_surface", "sel_core_A", minimum=-4.5, maximum=0.0)
    else:
        cmd.select("sel_core_A", "focal_chain and byres (focal_chain within 4.5 of partner_chains)")
        cmd.color("col_core", "sel_core_A")

    if hotspot_res_A:
        hs_expr = "+".join(str(r) for r in hotspot_res_A)
        cmd.show("sticks", f"focal_chain and resi {hs_expr} and not name C+O+N")
        cmd.color("col_core_deep", f"focal_chain and resi {hs_expr} and elem C")

    cmd.orient("focal_chain or partner_chains")
    rx, ry, rz = rot_xyz
    if rx: cmd.turn("x", rx)
    if ry: cmd.turn("y", ry)
    if rz: cmd.turn("z", rz)
    cmd.zoom("focal_chain or partner_chains", buffer=3.0)

    cmd.ray(res_px, res_px)
    cmd.png(str(out_png), dpi=600)
    print(f"[OK] Gallery {out_png.name}: chains={chains}, core_A={len(core_A)}")


def render_atomic_pair(pdb_id: str, assembly_id: int, model: str, focal_res_A: list[int], out_asm: Path, out_sng: Path, res_w: int = 1800, res_h: int = 1400) -> None:
    p_asm = DESIGN_DIR / f"{pdb_id}_{model}_assembly.pdb"
    p_sng = DESIGN_DIR / f"{pdb_id}_{model}_single.pdb"
    if not (p_asm.is_file() and p_sng.is_file()):
        print(f"[SKIP] Design pair not found for {pdb_id}/{model} in {DESIGN_DIR}")
        return

    core_map, _ = load_core_and_delta(pdb_id, assembly_id, model=model)
    core_A = sorted(core_map.get("A", set()))
    core_expr = "+".join(str(r) for r in (core_A if core_A else focal_res_A))
    hs_expr = "+".join(str(r) for r in focal_res_A)

    studio()
    cmd.load(str(p_asm), "pose_asm")
    cmd.load(str(p_sng), "pose_sng")
    cmd.remove("not polymer.protein")
    cmd.align("pose_sng and name CA", "pose_asm and name CA")

    cmd.orient(f"pose_asm and chain A and resi {core_expr}")
    cmd.turn("y", 22.0)
    cmd.turn("x", -10.0)
    cmd.zoom(f"pose_asm and chain A and resi {hs_expr}", buffer=7.5)
    locked_view = cmd.get_view()

    for tag, obj, out_png, is_single in [("assembly", "pose_asm", out_asm, False), ("single", "pose_sng", out_sng, True)]:
        cmd.hide("everything")
        cmd.create("cur_A", f"{obj} and chain A")
        cmd.create("cur_B", f"{obj} and not chain A")

        cmd.show("cartoon", "cur_A or cur_B")
        cmd.color("col_surface", "cur_A")
        cmd.color("col_sky", "cur_B")
        cmd.set("cartoon_transparency", 0.35, "cur_A")
        cmd.set("cartoon_transparency", 0.55, "cur_B")

        cmd.show("surface", "cur_B")
        cmd.color("col_partner", "cur_B")
        cmd.set("transparency", 0.78, "cur_B")

        sel_core = f"cur_A and resi {core_expr} and sidechain"
        cmd.show("sticks", sel_core)
        cmd.color("col_surface", f"{sel_core} and elem C")
        cmd.color("col_partner", f"{sel_core} and resn {RESN_HYDRO} and elem C")
        cmd.color("col_core",    f"{sel_core} and resn {RESN_CHARGED} and elem C")
        cmd.util.cnc(sel_core)

        sel_hs = f"cur_A and resi {hs_expr} and sidechain"
        cmd.show("spheres", sel_hs)
        cmd.set("sphere_transparency", 0.58, sel_hs)
        cmd.color("col_core_deep" if is_single else "col_partner", f"{sel_hs} and resn {RESN_CHARGED if is_single else RESN_HYDRO} and elem C")

        cmd.select("partner_contacts", f"cur_B and byres (cur_B within 4.5 of ({sel_hs}))")
        cmd.show("sticks", "partner_contacts and sidechain")
        cmd.set("stick_radius", 0.12, "partner_contacts")
        cmd.color("col_sky", "partner_contacts and elem C")

        cmd.set_view(locked_view)
        cmd.ray(res_w, res_h)
        cmd.png(str(out_png), dpi=600)
        cmd.delete("cur_A")
        cmd.delete("cur_B")
        print(f"[OK] Atomic {tag} -> {out_png.name}")


if __name__ == "__main__":
    ASSETS.mkdir(parents=True, exist_ok=True)
    render_gallery_card("5VR6", 1, ASSETS / "_gallery_5vr6_dimer.png", ["col_partner"], [436, 433, 408])
    render_gallery_card("3U1K", 1, ASSETS / "_gallery_3u1k_trimer.png", ["col_partner", "col_soluble"], [377, 633, 406])
    render_gallery_card("4D1N", 1, ASSETS / "_gallery_4d1n_tetramer.png", ["col_partner", "col_soluble", "col_rim"], [681, 337, 636])
    render_atomic_pair("139L", 2, "proteinmpnn", [4, 68, 79], ASSETS / "_atomic_139l_assembly.png", ASSETS / "_atomic_139l_single.png")
    render_atomic_pair("5VR6", 1, "proteinmpnn", [436, 433, 408], ASSETS / "_atomic_5vr6_assembly.png", ASSETS / "_atomic_5vr6_single.png")
    print("[DONE] All structural gallery assets rendered.")
