#!/usr/bin/env python3
"""Correlate assembly-vs-single inverse-folding scores with ProteinGym DMS."""
import collections, csv, json, math, os, re, statistics
import numpy as np
from scipy.stats import spearmanr, wilcoxon
from Bio import Align
from Bio.Align import substitution_matrices
ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
B=os.path.join(ROOT,"results/pg_bench")
META={r["DMS_id"]:r for r in csv.DictReader(open(os.environ.get("PROTEINGYM_METADATA", os.path.join(ROOT, "data/raw/proteingym/DMS_substitutions.csv"))))}
AA="ACDEFGHIKLMNPQRSTVWY"
aligner=Align.PairwiseAligner(); aligner.substitution_matrix=substitution_matrices.load("BLOSUM62")
aligner.open_gap_score=-11; aligner.extend_gap_score=-1; aligner.mode="global"
def chain_res(path,chain):
    out=[];seen=set()
    for l in open(path):
        if not l.startswith("ATOM") or l[21]!=chain: continue
        k=(int(l[22:26]),l[26].strip())
        if k in seen: continue
        seen.add(k); out.append(k)
    return out
def map_target(target,order):
    # sequence from PDB residues: read resname separately
    return order
def pdb_seq(path,chain):
    seq=[];seen=set()
    aa3={"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G","HIS":"H",
         "ILE":"I","LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P","SER":"S","THR":"T","TRP":"W",
         "TYR":"Y","VAL":"V"}
    for l in open(path):
        if not l.startswith("ATOM") or l[21]!=chain: continue
        k=(int(l[22:26]),l[26].strip())
        if k in seen: continue
        seen.add(k); seq.append(aa3.get(l[17:20].strip(),"X"))
    return "".join(seq)
def align_map(target,chain_seq,order):
    al=aligner.align(chain_seq.upper(),target.upper())[0]
    ident=0; n=0
    for (c0,c1),(d0,d1) in zip(al.aligned[0],al.aligned[1]):
        for k in range(c1-c0):
            n+=1; ident+= chain_seq[c0+k]==target[d0+k]
    identity=ident/max(n,1)
    m={}
    for (c0,c1),(d0,d1) in zip(al.aligned[0],al.aligned[1]):
        for k in range(c1-c0):
            if c0+k<len(order) and d0+k<len(target): m[d0+k]=order[c0+k]
    return m,identity
def pdb_order_all(path):
    """Order exactly as ProteinMPNN parse_PDB concatenates chains, including gaps."""
    CH="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    chains={}
    for l in open(path):
        if not l.startswith("ATOM"): continue
        ch=l[21]; num=int(l[22:26]); ic=l[26] if l[26]!=" " else ""
        chains.setdefault(ch,set()).add((num,ic))
    out=[]
    for ch in sorted(chains,key=lambda c:CH.index(c) if c in CH else 999):
        res=chains[ch]; nums=[n for n,_ in res]
        for n in range(min(nums),max(nums)+1):
            ics=sorted(ic for nn,ic in res if nn==n)
            if not ics: out.append((ch,n,None))
            else: out.extend((ch,n,ic) for ic in ics)
    return out
def mpnn_npz(path,pdb):
    d=np.load(path); lp=d["log_p"]
    if lp.ndim==3: lp=lp.mean(axis=0)
    return lp,pdb_order_all(pdb),d["S"]
def esm_npz(path):
    d=np.load(path); return d["logp"],[tuple(x.split("|")) for x in d["order"]],str(d["seq"])
def main():
    rows=list(csv.DictReader(open(os.path.join(B,"manifest.tsv")),delimiter="\t"))
    EXCLUDE={"DLG4_RAT_McLaughlin_2012":"selected assembly 2XKX is CA-only; ProteinMPNN returns zeros"}
    rows=[r for r in rows if r["DMS_id"] not in EXCLUDE]
    res=[]
    for r in rows:
        meta=META[r["DMS_id"]]
        target=meta["target_seq"]
        single=os.path.join(B,f"{r['DMS_id']}_single.pdb")
        order=chain_res(single,r["target_chain"])
        seq=pdb_seq(single,r["target_chain"])
        m,identity=align_map(target,seq,order)
        if identity<0.70: continue
        cls=json.load(open(os.path.join(B,f"{r['DMS_id']}_classes.json")))["classes"]
        f=os.path.join(os.environ.get("PROTEINGYM_SUBS", os.path.join(ROOT, "data/raw/proteingym/subs/DMS_ProteinGym_substitutions")),r["DMS_id"]+".csv")
        muts=[]; vals=[]; comps=[]
        with open(f) as fh:
            for row in csv.DictReader(fh):
                mm=re.match(r"^([A-Z])(\d+)([A-Z])$",row["mutant"].strip())
                if not mm: continue
                try: score=float(row["DMS_score"])
                except ValueError: continue
                i=int(mm.group(2))-1
                if i not in m: continue
                key=m[i]; c=cls.get(f"{r['target_chain']}|{key[0]}|{key[1]}","")
                muts.append((i,mm.group(1),mm.group(3))); vals.append(score); comps.append(c)
        if len(vals)<20: continue
        rec={"DMS_id":r["DMS_id"],"pdb":r["pdb"],"accession":r["accession"],"n_mut":len(vals),
             "n_core":sum(1 for c in comps if c=="interface_core")}
        for model in ("proteinmpnn","solublempnn","esmif"):
            dls={}
            for kind in ("assembly","single"):
                p=(os.path.join(B,"esm",f"{r['DMS_id']}_{kind}.npz") if model=="esmif"
                   else os.path.join(B,"npz",model,f"{r['DMS_id']}_{kind}.npz"))
                if not os.path.exists(p): continue
                if model=="esmif":
                    lp,order,eseq=esm_npz(p)
                    pos={(int(rr),ic):i for i,(rr,ic) in enumerate(order)}
                else:
                    lp,order,S=mpnn_npz(p, os.path.join(B,f"{r['DMS_id']}_{kind}.pdb"))
                    smap={i:int(S[i]) for i in range(len(S))}
                    pos={(ch,rr,ic):i for i,(ch,rr,ic) in enumerate(order) if ch==r["target_chain"]}
                    pos={(rr,ic):i for (ch,rr,ic),i in pos.items()}
                dl={}
                for n,(idx,wt,mut) in enumerate(muts):
                    key=m[idx]; i=pos.get(key)
                    if i is None or wt not in AA or mut not in AA: continue
                    if model=="esmif":
                        if i>=len(eseq) or eseq[i]!=wt: continue
                    else:
                        if smap.get(i,99)>=20 or AA[smap[i]]!=wt: continue
                    dl[n]=float(lp[i,AA.index(mut)]-lp[i,AA.index(wt)])
                dls[kind]=dl
            if len(dls)<2: continue
            common=set(dls["assembly"])&set(dls["single"])
            for subset in ("all","core","rim","surface","interior"):
                want={"all":None,"core":"interface_core","rim":"interface_rim",
                      "surface":"surface","interior":"interior"}[subset]
                idxs=[n for n in common if (want is None or comps[n]==want)]
                if len(idxs)<20: continue
                for kind in ("assembly","single"):
                    rho=spearmanr([dls[kind][n] for n in idxs],[vals[n] for n in idxs])
                    rec[f"{model}_{kind}_{subset}_rho"]=round(float(rho.statistic),3)
                    rec[f"{model}_{kind}_{subset}_n"]=len(idxs)
        res.append(rec)
    out=os.path.join(ROOT,"results/pg_bench_correlations.tsv")
    cols=sorted({k for r in res for k in r})
    with open(out,"w",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=cols,delimiter="\t"); w.writeheader(); w.writerows(res)
    print("wrote",out,len(res))
    for model in ("proteinmpnn","solublempnn","esmif"):
        a=[r.get(f"{model}_assembly_core_rho") for r in res]; s=[r.get(f"{model}_single_core_rho") for r in res]
        pairs=[(float(x),float(y)) for x,y in zip(a,s)
               if x not in (None,"") and y not in (None,"")
               and math.isfinite(float(x)) and math.isfinite(float(y))]
        if pairs:
            d=[x-y for x,y in pairs]
            print(model,"core pairs",len(pairs),"median diff",round(statistics.median(d),3),
                  "p",float(wilcoxon(d).pvalue))

if __name__=="__main__":
    main()
