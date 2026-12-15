#!/usr/bin/env python3
"""Batch runner for conditional probabilities on assemblies and single-chain inputs.

For each entry in the manifest two runs are made:
    <PDB>_assembly<N>.pdb  ->  <PDB>_assembly<N>.npz   (assembly input)
    <PDB>_single.pdb       ->  <PDB>_single.npz        (single-chain input)

Both PDBs share chain letters and residue numbering, so score differences are
attributable to the input context rather than numbering. Existing .npz files
are skipped, making runs resumable.

fp32 is used by default; entries above --fp16-over use the autocast wrapper
(code/08). The precision used for every entry is written to the run log."""
from __future__ import annotations

import csv
import os
import subprocess
import sys
import time

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MPNN_DIR = os.environ.get("PROTEINMPNN_DIR", os.path.join(ROOT, "external/ProteinMPNN"))
PY = os.environ.get("QUATPACK_PYTHON", "python3")
# model tag -> (weights directory, model name used by ProteinMPNN's loader)
# SolubleMPNN checkpoints load unchanged in ProteinMPNN's code.
MODELS = {
    "proteinmpnn": (os.path.join(MPNN_DIR, "vanilla_model_weights"), "v_48_020"),
    "solublempnn": (os.environ.get("LIGANDMPNN_DIR", os.path.join(ROOT, "external/LigandMPNN/model_params")), "solublempnn_v_48_020"),
}
INPUTS = os.path.join(ROOT, "data/raw/mpnn_inputs")
NPZDIR = os.path.join(ROOT, "results/mpnn_npz")
MANIFEST = os.path.join(ROOT, "results/mpnn_input_manifest.tsv")
RUNLOG = os.path.join(ROOT, "results/mpnn_run_log.tsv")
RUNNER = os.path.join(ROOT, "code/08_mpnn_cond_fp16.py")
ENTRY = os.path.join(MPNN_DIR, "protein_mpnn_run.py")


def n_residues(pdb_path):
    seen = set()
    with open(pdb_path) as fh:
        for l in fh:
            if l.startswith("ATOM"):
                seen.add((l[21], l[22:27]))
    return len(seen)


def run_one(pdb_path, out_folder, use_fp16, weights_dir, model_name, mode="full"):
    """mode='full'     : p(s_i | backbone, other side chains)  - the headline run
       mode='backbone' : p(s_i | backbone only)                - control that removes
                         the confound 'the model just saw the partner chain's
                         hydrophobic side chains and copied them'."""
    script = RUNNER if use_fp16 else ENTRY
    cmd = [PY, script,
           "--pdb_path", pdb_path,
           "--out_folder", out_folder,
           # upstream only writes an .npz inside the `elif args.conditional_probs_only`
           # branch; --conditional_probs_only_backbone merely flips what the model is
           # conditioned on. Setting the backbone flag alone exits 0 and writes
           # NOTHING, which is how stage 2 first produced an empty directory.
           "--conditional_probs_only", "1",
           "--batch_size", "1",
           "--model_name", model_name,
           "--path_to_model_weights", weights_dir,
           "--seed", "37"]
    if mode == "backbone":
        cmd += ["--conditional_probs_only_backbone", "1"]
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.time() - t0
    ok = "OutOfMemoryError" not in proc.stderr and proc.returncode == 0
    return ok, dt, (proc.stderr or "")[-300:]


def main():
    fp16_over = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
    model_tag = sys.argv[2] if len(sys.argv) > 2 else "proteinmpnn"
    max_new = int(sys.argv[3]) if len(sys.argv) > 3 else 0  # 0 = no cap
    max_residues = int(sys.argv[4]) if len(sys.argv) > 4 else 0  # 0 = no cap
    mode = sys.argv[5] if len(sys.argv) > 5 else "full"
    manifest = sys.argv[6] if len(sys.argv) > 6 else MANIFEST
    if model_tag not in MODELS:
        sys.exit(f"unknown model tag {model_tag!r}; known: {list(MODELS)}")
    weights_dir, model_name = MODELS[model_tag]
    outdir = NPZDIR if mode == "full" else NPZDIR + "_backbone"
    os.makedirs(outdir, exist_ok=True)

    rows = [r for r in csv.DictReader(open(manifest), delimiter="\t") if r["status"] == "ok"]
    rows.sort(key=lambda r: int(r["n_atoms_assembly"]))  # small first: early results

    new_log = not os.path.exists(RUNLOG)
    log = open(RUNLOG, "a", newline="")
    lw = csv.writer(log, delimiter="\t")
    if new_log:
        lw.writerow(["model", "mode", "pdb", "assembly_id", "input", "n_residues",
                     "precision", "seconds", "status", "note"])

    done = skipped = failed = 0      # jobs
    maxres_skipped = 0
    assemblies_done = 0              # assemblies with at least one new job this segment
    for r in rows:
        if max_new and assemblies_done >= max_new:
            print(f"  segment cap reached ({max_new} assemblies); stopping so the lock is released",
                  flush=True)
            break
        ran_this_assembly = False
        pdb, asm = r["pdb"], r["assembly_id"]
        jobs = [
            ("assembly", f"{pdb}_assembly{asm}.pdb", f"{pdb}_assembly{asm}.npz"),
            ("single", f"{pdb}_single.pdb", f"{pdb}_single.npz"),
        ]
        for kind, pdbf, npzf in jobs:
            src = os.path.join(INPUTS, pdbf)
            dst = os.path.join(outdir, f"{model_tag}_{npzf}")
            if os.path.exists(dst):
                skipped += 1
                continue
            if not os.path.exists(src):
                failed += 1
                lw.writerow([model_tag, mode, pdb, asm, kind, "", "", "", "missing_input", ""])
                continue
            nres = n_residues(src)
            if max_residues and kind == 'assembly' and nres > max_residues:
                maxres_skipped += 1
                break            # skip the whole assembly, not just this input
            use_fp16 = (fp16_over > 0) and nres > fp16_over
            ran_this_assembly = True
            ok, dt, note = run_one(src, outdir, use_fp16, weights_dir, model_name, mode)
            if ok:
                # ProteinMPNN writes into <out>/conditional_probs_only/<name>.npz
                produced = os.path.join(outdir, "conditional_probs_only", npzf)
                if os.path.exists(produced):
                    os.replace(produced, dst)
                else:
                    ok = False
                    note = "npz missing after run"
            lw.writerow([model_tag, mode, pdb, asm, kind, nres,
                         "fp16" if use_fp16 else "fp32",
                         round(dt, 1), "ok" if ok else "fail", note.replace("\n", " ")])
            log.flush()
            if ok:
                done += 1
            else:
                failed += 1
                print(f"  FAIL {pdb}-{asm} {kind}: {note[:120]}", flush=True)
            if done % 20 == 0 and done:
                print(f"  jobs done={done} assemblies={assemblies_done} "
                      f"skipped={skipped} failed={failed}", flush=True)
        if ran_this_assembly:
            assemblies_done += 1
    log.close()
    print(f"finished: done={done} skipped={skipped} failed={failed} "
          f"over_max_residues={maxres_skipped}")


if __name__ == "__main__":
    main()
