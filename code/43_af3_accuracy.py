#!/usr/bin/env python3
"""Compare 24 natural AF3 models with their crystal assemblies.

Chain mapping by sequence identity, global CA superposition, then interface
RMSD and cross-chain contact recovery. ipTM ROC/Youden J sets the gate.
"""
import collections, csv, itertools, json, os, re
import numpy as np
from Bio import Align
from Bio.Align import substitution_matrices
import gemmi

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AF3=os.path.join(ROOT,"results/af3_confidence.tsv")
PANEL=os.path.join(ROOT,"results/web_panel.tsv")
INPUTS=os.path.join(ROOT,"data/raw/mpnn_inputs")
CLASSIF=os.path.join(ROOT,"results/interface_classification.tsv")
OUT=os.path.join(ROOT,"results/af3_accuracy.tsv")
OUT_JSON=os.path.join(ROOT,"results/af3_gate.json")
AA3={"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E",
     "GLY":"G","HIS":"H","ILE":"I","LEU":"L","LYS":"K","MET":"M","PHE":"F",
     "PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V"}

def read_chains(path):
    st=gemmi.read_structure(path); model=st[0]
    out={}
    for ch in model:
        res=[]; seq=[]
        for r in ch:
            if r.name not in AA3: continue
            ca=r.find_atom("CA", "*")
            if ca is None: continue
            res.append((r.seqid.num, r.seqid.icode.strip(), np.array([ca.pos.x,ca.pos.y,ca.pos.z])))
            seq.append(AA3[r.name])
        if res: out[ch.name]={"res":res,"seq":"".join(seq)}
    return out

def chainmap(path):
    m={}
    p=path.replace(".pdb",".chainmap.tsv")
    if os.path.exists(p):
        for r in csv.DictReader(open(p),delimiter="\t"): m[r["exported_chain"]]=r["auth_chain"]
    return m

def kabsch(P,Q):
    pc=P.mean(0); qc=Q.mean(0); P0=P-pc; Q0=Q-qc
    U,S,Vt=np.linalg.svd(P0.T@Q0); d=np.sign(np.linalg.det(Vt.T@U.T))
    D=np.diag([1,1,d]); R=Vt.T@D@U.T
    return R, qc-R@pc

def main():
    panel={int(r["n_index"]):r for r in csv.DictReader(open(PANEL),delimiter="\t")}
    af3=[r for r in csv.DictReader(open(AF3),delimiter="\t") if r["kind"]=="natural"]
    comp=collections.defaultdict(dict)
    for r in csv.DictReader(open(CLASSIF),delimiter="\t"):
        comp[r["pdb"]][(r["auth_chain"],int(r["auth_seq"]))]=r["compartment"]
    rows=[]
    aligner=Align.PairwiseAligner(); aligner.substitution_matrix=substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score=-11; aligner.extend_gap_score=-1
    for a in af3:
        t=int(a["target"].split("_")[0][1:]); p=panel[t]; pdb=p["pdb"]; asm=p["assembly_id"]
        cpath=os.path.join(INPUTS,f"{pdb}_assembly{asm}.pdb")
        if not os.path.exists(cpath): continue
        try:
            cryst=read_chains(cpath); af=read_chains(os.path.join(ROOT,"data/af3",a["target"],"natural","model_0.cif"))
        except Exception as e:
            print("skip",pdb,e); continue
        cm=chainmap(cpath)
        af_ids=sorted(af); cr_ids=sorted(cryst)
        alignments={}
        for ac in af_ids:
            for cc in cr_ids:
                alignments[(ac,cc)]=aligner.align(cryst[cc]["seq"],af[ac]["seq"])[0]
        def build(order):
            mapping={ac:cc for ac,cc in zip(af_ids,order)}
            maps={}; P=[]; Q=[]
            for ac,cc in mapping.items():
                al=alignments[(ac,cc)]; cmap={}
                for (c0,c1),(a0,a1) in zip(al.aligned[0],al.aligned[1]):
                    for k in range(c1-c0): cmap[c0+k]=a0+k
                maps[cc]=(ac,cmap)
                for ci_i,ai_i in cmap.items():
                    if ci_i<len(cryst[cc]["res"]) and ai_i<len(af[ac]["res"]):
                        P.append(cryst[cc]["res"][ci_i][2]); Q.append(af[ac]["res"][ai_i][2])
            return mapping,maps,np.array(P),np.array(Q)
        best=None
        for order in itertools.permutations(cr_ids,len(af_ids)):
            mapping,maps,P,Q=build(order)
            if len(P)<50: continue
            R,t=kabsch(Q,P); Qa=(R@Q.T).T+t
            rms=float(np.sqrt(np.mean(np.sum((P-Qa)**2,axis=1))))
            if best is None or rms<best[0]: best=(rms,mapping,maps,P,Q,R,t)
        if best is None: continue
        grms,mapping,maps,P,Q,R,t=best
        # global RMSD
        grms=float(np.sqrt(np.mean(np.sum((P-Qa)**2,axis=1))))
        # interface core residues in crystal: auth chain mapping
        core_idx=[]
        for ci,(cc,(ac,cmap)) in enumerate(maps.items()):
            auth=cm.get(cc,cc)
            for ci_i,(num,ic,xyz) in enumerate(cryst[cc]["res"]):
                if comp.get(pdb,{}).get((auth,num))=="interface_core": core_idx.append((cc,ci_i))
        # build transformed AF3 coords lookup by chain
        af_coord={}
        for cc,(ac,cmap) in maps.items():
            for ci_i,ai_i in cmap.items():
                if ai_i<len(af[ac]["res"]):
                    af_coord[(cc,ci_i)]=R@af[ac]["res"][ai_i][2]+t
        ious=[]
        for key in core_idx:
            if key in af_coord:
                ious.append(np.linalg.norm(cryst[key[0]]["res"][key[1]][2]-af_coord[key]))
        irms=float(np.sqrt(np.mean(np.square(ious)))) if ious else None
        # cross-chain contacts at 8 A (CA), crystal vs AF3, preserving chain mapping
        def contacts(coordfun):
            by_chain=collections.defaultdict(list)
            for cc,(ac,cmap) in maps.items():
                for ci_i in range(len(cryst[cc]["res"])):
                    if (cc,ci_i) in coordfun: by_chain[cc].append((ci_i,coordfun[(cc,ci_i)]))
            pairs=set()
            for c1 in by_chain:
                for c2 in by_chain:
                    if c1>=c2: continue
                    for i,x in by_chain[c1]:
                        for j,y in by_chain[c2]:
                            if np.linalg.norm(x-y)<8.0: pairs.add((c1,i,c2,j))
            return pairs
        cry_coord={(cc,i):cryst[cc]["res"][i][2] for cc in cryst for i in range(len(cryst[cc]["res"]))}
        cry_contacts=contacts(cry_coord)
        af_contacts=contacts(af_coord)
        # only contacts involving an interface-core residue
        core_set=set(core_idx)
        core_contacts=[p for p in cry_contacts if (p[0],p[1]) in core_set or (p[2],p[3]) in core_set]
        recovered=sum(1 for p in core_contacts if p in af_contacts)
        rec=recovered/len(core_contacts) if core_contacts else None
        rows.append({"target":a["target"],"pdb":pdb,"assembly":asm,"n_chains":len(af),
                     "iptm":float(a["iptm"]),"global_rmsd":round(grms,2),
                     "interface_core_rmsd":round(irms,2) if irms else "",
                     "core_contact_recovery":round(rec,3) if rec is not None else "",
                     "n_core_res":len(ious),"n_core_contacts":len(core_contacts),
                     "chain_pairs":len(mapping)})
    with open(OUT,"w",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=list(rows[0].keys()),delimiter="\t"); w.writeheader(); w.writerows(rows)
    # ROC / Youden without sklearn
    y=np.array([1 if (r["interface_core_rmsd"]!="" and float(r["interface_core_rmsd"])<=4.0 and r["core_contact_recovery"]!="" and float(r["core_contact_recovery"])>=0.5) else 0 for r in rows])
    score=np.array([r["iptm"] for r in rows])
    out={"n":len(rows),"n_success":int(y.sum()),"success_definition":"interface-core RMSD <= 4 A and core-contact recovery >= 0.5"}
    if 0<y.sum()<len(y):
        P=int(y.sum()); N=len(y)-P
        pts=[(0.0,0.0)]
        best=(-1,None)
        for t in sorted(set(score),reverse=True):
            pred=score>=t; tp=int((pred&(y==1)).sum()); fp=int((pred&(y==0)).sum())
            tpr=tp/P; fpr=fp/N; pts.append((fpr,tpr))
            j=tpr-fpr
            if j>best[0]: best=(j,(t,tpr,fpr))
        pts=sorted(set(pts+[(1.0,1.0)]))
        auc=float(np.trapezoid([p[1] for p in pts],[p[0] for p in pts]))
        out.update({"auc":auc,"youden_j":float(best[0]),
                    "tau_star":float(best[1][0]),"tpr":float(best[1][1]),"fpr":float(best[1][2])})
    from scipy.stats import spearmanr
    out["spearman_iptm_vs_irmsd"]=float(spearmanr(score,[float(r["interface_core_rmsd"]) for r in rows]).statistic)
    out["spearman_iptm_vs_recovery"]=float(spearmanr(score,[float(r["core_contact_recovery"]) for r in rows]).statistic)
    json.dump(out,open(OUT_JSON,"w"),indent=1); print(json.dumps(out,indent=1))
    for r in rows: print(r)

if __name__=="__main__": main()
