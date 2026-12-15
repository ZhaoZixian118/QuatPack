#!/usr/bin/env python3
"""Packstat and shape-complementarity (sc) on the already relaxed design poses.

No relaxation is repeated: InterfaceAnalyzerMover is run with
set_pack_separated(False), so the geometry of the saved pose is measured
directly. These are pure geometric quantities and therefore independent of the
Ref2015 solvation model.
"""
import collections, csv, json, os, statistics, sys
import pyrosetta
from pyrosetta import pose_from_pdb
from pyrosetta.rosetta.protocols.analysis import InterfaceAnalyzerMover

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TABLE=os.path.join(ROOT,"results/pyrosetta_decomp.tsv")
POSEDIR=os.path.join(ROOT,"results/relaxed_poses")
OUT=os.path.join(ROOT,"results/sc_value.tsv")
OUT_JSON=os.path.join(ROOT,"results/sc_value.json")

def main():
    limit=int(sys.argv[1]) if len(sys.argv)>1 else 0
    pyrosetta.init("-mute all -ignore_unrecognized_res 1 -ignore_zero_occupancy false")
    sf=pyrosetta.get_score_function()
    rows=[r for r in csv.DictReader(open(TABLE),delimiter="\t") if r.get("ddg") and r.get("qcm_pass")=="1"]
    if limit: rows=rows[:limit]
    out=[]
    for n,r in enumerate(rows,1):
        p=os.path.join(POSEDIR,f"{r['pdb']}_{r['model']}_{r['context']}.pdb")
        if not os.path.exists(p): continue
        pose=pose_from_pdb(p)
        if pose.num_chains()<2: continue
        chains=[pose.pdb_info().chain(pose.chain_begin(i)) for i in range(1,pose.num_chains()+1)]
        ia=InterfaceAnalyzerMover("_".join(chains[:2]))
        ia.set_pack_input(False); ia.set_pack_separated(False)
        ia.set_compute_packstat(True); ia.set_scorefunction(sf)
        ia.apply(pose)
        out.append({"pdb":r["pdb"],"model":r["model"],"context":r["context"],
                    "sc_value":round(float(ia.get_all_data().sc_value),4),
                    "packstat":round(float(ia.get_all_data().packstat),4),
                    "dSASA":round(float(ia.get_interface_delta_sasa()),1)})
        if n%25==0: print(n,flush=True)
    with open(OUT,"w",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=list(out[0].keys()),delimiter="\t"); w.writeheader(); w.writerows(out)
    per=collections.defaultdict(dict)
    for r in out: per[(r["pdb"],r["model"])][r["context"]]=r
    def _ok_area(v):
        try:
            return float(v["assembly"]["dSASA"]) > 0 and float(v["single"]["dSASA"]) > 0
        except (KeyError, TypeError, ValueError):
            return False

    pairs=[v for v in per.values() if len(v)==2 and _ok_area(v)]
    summary={"rows":len(out),"pairs":len(pairs)}
    for k in ("sc_value","packstat","dSASA"):
        vals=[v["single"][k]-v["assembly"][k] for v in pairs]
        summary[k]={"median_paired_diff":round(statistics.median(vals),4),
                    "mean_paired_diff":round(statistics.mean(vals),4)}
    json.dump(summary,open(OUT_JSON,"w"),indent=1); print(json.dumps(summary,indent=1))

if __name__=="__main__": main()
