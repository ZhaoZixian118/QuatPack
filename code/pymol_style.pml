# PyMOL visual template for QuatPack figures
# Matches code/plot_style.py PALETTE hex codes 1-to-1.
# Run in PyMOL: @code/pymol_style.pml

bg_color white
set ray_opaque_background, off
set antialias, 2
set orthoscopic, on
set depth_cue, off

# Soft ambient-occlusion studio lighting (Nature Structural & Molecular Biology style)
set ray_trace_mode, 1
set ray_trace_gain, 0.06
set ray_trace_color, 0x1F2933
set ambient_occlusion_mode, 1
set ambient_occlusion_scale, 14.0
set ambient, 0.42
set direct, 0.55
set reflect, 0.15
set specular, 0.12
set shininess, 15
set ray_shadow, off

# RGB colors matching code/plot_style.py
set_color col_surface,   [0.886, 0.910, 0.941]   # #E2E8F0 soft cool silver
set_color col_core,      [0.851, 0.373, 0.349]   # #D95F59 coral red (interface core)
set_color col_rim,       [0.902, 0.624, 0.000]   # #E69F00 amber gold (interface rim)
set_color col_mono_core, [0.278, 0.333, 0.412]   # #475569 slate gray (monomer core)
set_color col_partner,   [0.169, 0.424, 0.690]   # #2B6CB0 scientific deep blue
set_color col_soluble,   [0.165, 0.616, 0.561]   # #2A9D8F teal green

set surface_quality, 1
set solvent_radius, 1.4
hide everything
show surface, all
color col_surface, all

# Example usage for 1AHG (inject residue lists from results/interface_classification.tsv):
# select iface_core, chain A+B and resi <core_resi>
# select iface_rim,  chain A+B and resi <rim_resi>
# color col_core, iface_core
# color col_rim,  iface_rim
# ray 2400, 1600
# png figures/fig1b_compartments_hq.png, dpi=600
python
import os
from pymol import cmd

os.makedirs("assets", exist_ok=True)

def _load_pdb(pdb_id, obj_name, local_dirs=("data/pdb", "structures", ".")):
    for d in local_dirs:
        for ext in (".pdb", ".cif"):
            cand = os.path.join(d, f"{pdb_id}{ext}")
            if os.path.isfile(cand):
                cmd.load(cand, obj_name)
                return
    cmd.fetch(pdb_id, name=obj_name, async_=0)

def _studio():
    cmd.bg_color("white"); cmd.set("ray_opaque_background", 0)
    cmd.set("antialias", 2); cmd.set("orthoscopic", 1); cmd.set("depth_cue", 0)
    cmd.set("ray_trace_mode", 1); cmd.set("ray_trace_gain", 0.06)
    cmd.set("ambient_occlusion_mode", 1); cmd.set("ambient_occlusion_scale", 14.0)
    cmd.set("ray_shadow", 0); cmd.set("surface_quality", 1)

def render_toc_pymol(out_png="assets/toc_pymol_raw.png"):
    cmd.delete("all"); _studio(); _load_pdb("1AHG", "raw"); cmd.remove("not polymer.protein")
    cmd.create("left_single", "raw and chain A")
    cmd.create("right_asm", "raw and chain A")
    cmd.delete("raw")
    cmd.orient("left_single")
    cmd.translate([-26.0, 0.0, 0.0], "left_single", camera=1)
    cmd.translate([26.0, 0.0, 0.0], "right_asm", camera=1)
    cmd.rotate("y", 180.0, "right_asm", camera=1)
    cmd.hide("everything"); cmd.show("surface", "left_single or right_asm")
    cmd.color("col_surface", "left_single or right_asm")
    cmd.color("col_core", "left_single and resn ASP+GLU+LYS+ARG")
    cmd.color("col_rim", "right_asm and resn ALA+VAL+ILE+LEU+MET+PHE+TRP+PRO")
    cmd.zoom("left_single or right_asm", buffer=4.0)
    cmd.ray(2400, 1200); cmd.png(out_png, dpi=600)

def render_fig3d_pymol(out_png="assets/fig3d_pymol_raw.png"):
    cmd.delete("all"); _studio(); _load_pdb("1AHG", "dimer"); cmd.remove("not polymer.protein")
    cmd.hide("everything"); cmd.show("surface", "dimer and chain A+B")
    cmd.color("col_surface", "dimer and chain A"); cmd.color("col_partner", "dimer and chain B")
    cmd.select("iface", "dimer and byres ((chain A within 4.5 of chain B) or (chain B within 4.5 of chain A))")
    cmd.color("col_core", "iface and resn ALA+VAL+ILE+LEU+MET+PHE+TRP+PRO")
    cmd.color("col_soluble", "iface and resn ASP+GLU+LYS+ARG")
    cmd.show("sticks", "iface and sidechain"); cmd.set("stick_radius", 0.16)
    cmd.orient("iface"); cmd.zoom("iface", buffer=3.5); cmd.clip("slab", 16.0)
    cmd.ray(2400, 1600); cmd.png(out_png, dpi=600)

def render_fig5b_pymol(out_png="assets/fig5b_9kjt_1zbh_pymol.png"):
    cmd.delete("all"); _studio()
    _load_pdb("9KJT", "t9kjt"); _load_pdb("1ZBH", "t1zbh")
    cmd.remove("not polymer.protein"); cmd.hide("everything")
    cmd.show("surface", "t9kjt or t1zbh"); cmd.set("transparency", 0.35)
    cmd.color("col_partner", "t9kjt and chain A"); cmd.color("col_rim", "t9kjt and chain B"); cmd.color("col_soluble", "t9kjt and chain C")
    cmd.color("col_partner", "t1zbh and chain A"); cmd.color("col_core", "t1zbh and chain B")
    cmd.orient("t9kjt")
    cmd.translate([-34.0, 0.0, 0.0], "t9kjt", camera=1)
    cmd.translate([34.0, 0.0, 0.0], "t1zbh", camera=1)
    cmd.zoom("t9kjt or t1zbh", buffer=6.0)
    cmd.ray(2400, 1200); cmd.png(out_png, dpi=600)

def render_all_assets():
    render_toc_pymol(); render_fig3d_pymol(); render_fig5b_pymol()

cmd.extend("render_toc_pymol", render_toc_pymol)
cmd.extend("render_fig3d_pymol", render_fig3d_pymol)
cmd.extend("render_fig5b_pymol", render_fig5b_pymol)
cmd.extend("render_all_assets", render_all_assets)
python end
