#!/usr/bin/env python3
"""Run ProteinMPNN and SolubleMPNN conditional probabilities on the 14 benchmark assays."""
import csv, os, shutil, subprocess, sys, time
ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT=os.path.join(ROOT,"results/pg_bench/npz"); RAW=os.path.join(ROOT,"results/pg_bench/raw_npz")
PYTHON=os.environ.get("QUATPACK_PYTHON","python3")
ENTRY=os.path.join(ROOT,"code/08_mpnn_cond_fp16.py")
MPNN=os.environ.get("PROTEINMPNN_DIR", os.path.join(ROOT,"external/ProteinMPNN"))
SOLUBLE=os.environ.get("SOLUBLEMPNN_WEIGHTS_DIR", os.path.join(MPNN,"soluble_model_weights"))
MODELS={"proteinmpnn":os.path.join(MPNN,"vanilla_model_weights"),
        "solublempnn":SOLUBLE}
rows=list(csv.DictReader(open(os.path.join(ROOT,"results/pg_bench/manifest.tsv")),delimiter="\t"))
log=open(os.path.join(ROOT,"logs/pg_bench_mpnn.log"),"a",buffering=1)
for model,wdir in MODELS.items():
    od=os.path.join(OUT,model); os.makedirs(od,exist_ok=True)
    for r in rows:
        for kind in ("assembly","single"):
            src=os.path.join(ROOT,"results/pg_bench",f"{r['DMS_id']}_{kind}.pdb")
            dst=os.path.join(od,f"{r['DMS_id']}_{kind}.npz")
            if os.path.exists(dst): continue
            t=time.time()
            p=subprocess.run([PYTHON,ENTRY,"--pdb_path",src,"--out_folder",RAW,
                              "--conditional_probs_only","1","--batch_size","1",
                              "--pdb_path_chains","A","--num_seq_per_target","8",
                              "--model_name","v_48_020","--path_to_model_weights",wdir,
                              "--seed","37"],capture_output=True,text=True)
            produced=os.path.join(RAW,"conditional_probs_only",f"{r['DMS_id']}_{kind}.npz")
            if p.returncode==0 and os.path.exists(produced):
                shutil.move(produced,dst); status="ok"
            else:
                status="fail:"+(p.stderr or "")[-200:].replace("\n"," ")
            log.write(f"{model}\t{r['DMS_id']}\t{kind}\t{time.time()-t:.1f}\t{status}\n")
            print(model,r['DMS_id'],kind,status,flush=True)
print("done")
