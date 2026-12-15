#!/usr/bin/env python3
"""ProteinGym pre-screen stage 2: count DMS single mutants at homo-oligomeric
interface-core positions for the assays flagged in stage 1."""
import collections, csv, importlib.util, os, re, sys, urllib.request
import numpy as np
from Bio import Align
from Bio.Align import substitution_matrices
ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ASM=os.path.join(ROOT,"data/raw/assemblies"); os.makedirs(ASM,exist_ok=True)
DMS=os.environ.get("PROTEINGYM_SUBS", os.path.join(ROOT, "data/raw/proteingym/subs/DMS_ProteinGym_substitutions"))
spec=importlib.util.spec_from_file_location("iface",os.path.join(ROOT,"code/03_interface_dRASA.py"))
iface=importlib.util.module_from_spec(spec); spec.loader.exec_module(iface)
iface.ASMDIR=ASM
# the module only fills SIFTS_MAP inside main(); do it here for the PDBS we need
_want=sorted({r["homo_pdb"] for r in list(csv.DictReader(open(os.path.join(ROOT,"results/pg_prescreen_stage1.tsv")),delimiter="\t")) if int(r["n_homo_pdb"])>0})
iface.SIFTS_MAP=iface.load_sifts_all(_want)

rows=list(csv.DictReader(open(os.path.join(ROOT,"results/pg_prescreen_stage1.tsv")),delimiter="\t"))
META={r["DMS_id"]:r for r in csv.DictReader(open(os.environ.get("PROTEINGYM_METADATA", os.path.join(ROOT, "data/raw/proteingym/DMS_substitutions.csv"))))}
cand=[r for r in rows if int(r["n_homo_pdb"])>0]
print("candidate assays",len(cand),flush=True)
need=sorted({(r["homo_pdb"],r["assembly_id"],r["accession"]) for r in cand})
print("assemblies",len(need),flush=True)

def fetch(pdb,asm):
    p=os.path.join(ASM,f"{pdb}-assembly{asm}.cif.gz")
    if os.path.exists(p) and os.path.getsize(p)>1000: return p
    url=f"https://files.rcsb.org/download/{pdb}-assembly{asm}.cif.gz"
    try:
        urllib.request.urlretrieve(url,p); return p
    except Exception as e:
        print("download fail",pdb,asm,e,flush=True); return None

aligner=Align.PairwiseAligner(); aligner.substitution_matrix=substitution_matrices.load("BLOSUM62")
aligner.open_gap_score=-11; aligner.extend_gap_score=-1; aligner.mode="global"

def chain_residues(rows):
    """auth_chain -> [(auth_seq, icode, res1, compartment)] in PDB order."""
    out=collections.defaultdict(list); seen=set()
    for r in rows:
        k=(r["auth_chain"],r["auth_seq"],r["icode"])
        if k in seen: continue
        seen.add(k); out[r["auth_chain"]].append((int(r["auth_seq"]),r["icode"],r["res1"],r["compartment"]))
    for ch in out: out[ch].sort(key=lambda x:(x[0],x[1]))
    return out

def map_positions(target, chain):
    seq="".join(x[2] for x in chain)
    al=aligner.align(seq.upper(),target.upper())[0]
    m={}
    for (c0,c1),(d0,d1) in zip(al.aligned[0],al.aligned[1]):
        for k in range(c1-c0):
            ci=c0+k; di=d0+k
            if ci<len(chain) and di<len(target): m[di]=chain[ci]
    return m

results=[]; classes={}
for pdb,asm,acc in need:
    path=fetch(pdb,asm)
    if not path: continue
    try:
        res,err=iface.process_entry(pdb,asm,acc)
    except Exception as e:
        print("classify fail",pdb,asm,e,flush=True); continue
    if err or not res: print("no class",pdb,asm,err,flush=True); continue
    rows_i,summary=res; classes[(pdb,asm)]=chain_residues(rows_i)
    print("classified",pdb,asm,summary["n_interface_core"],"core",flush=True)

for r in cand:
    key=(r["homo_pdb"],r["assembly_id"])
    ch=classes.get(key)
    if not ch: continue
    target=META[r["DMS_id"]]["target_seq"]
    # choose the chain with the largest alignment coverage
    best=None
    for c,residues in ch.items():
        m=map_positions(target,residues)
        if best is None or len(m)>len(best[1]): best=(c,m)
    if not best: continue
    chain_id,posmap=best
    f=os.path.join(DMS,r["DMS_id"]+".csv")
    if not os.path.exists(f): print("missing DMS",r["DMS_id"],flush=True); continue
    core=0; total=0; seenpos=set()
    with open(f) as fh:
        for row in csv.DictReader(fh):
            mut=row["mutant"]
            if ":" in mut: continue
            m=re.match(r"^[A-Z](\d+)([A-Z])$",mut.strip())
            if not m: continue
            total+=1
            i=int(m.group(1))-1
            info=posmap.get(i)
            if info and info[3]=="interface_core":
                core+=1; seenpos.add(info[0])
    results.append({"DMS_id":r["DMS_id"],"pdb":r["homo_pdb"],"assembly_id":r["assembly_id"],
                    "chain":chain_id,"n_single":total,"n_core_mut":core,"n_core_pos":len(seenpos),
                    "seq_len":len(target),"aligned":len(posmap)})
    print(r["DMS_id"],"core",core,"/",total,flush=True)

out=os.path.join(ROOT,"results/pg_prescreen_stage2.tsv")
with open(out,"w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=list(results[0].keys()),delimiter="\t"); w.writeheader(); w.writerows(results)
tot_core=sum(r["n_core_mut"] for r in results)
print(f"assays with core mutations: {sum(1 for r in results if r['n_core_mut']>0)} / {len(results)}")
print("total core single mutants",tot_core)
