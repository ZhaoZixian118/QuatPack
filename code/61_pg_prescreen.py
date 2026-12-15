#!/usr/bin/env python3
"""ProteinGym pre-screen stage 1: which assays are homo-oligomeric?

Resolves ProteinGym UniProt_ID values (accessions or gene names) to UniProt
accessions, maps them to PDB through the local SIFTS table, and asks RCSB
whether any entry has a homo-oligomeric biological assembly.
"""
import collections, csv, gzip, json, os, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PG=os.environ.get("PROTEINGYM_METADATA", os.path.join(ROOT, "data/raw/proteingym/DMS_substitutions.csv"))
SIFTS=os.environ.get("SIFTS_PATH", os.path.join(ROOT, "data/raw/sifts/pdb_chain_uniprot.tsv.gz"))
OUT=os.path.join(ROOT,"results/pg_prescreen_stage1.tsv"); CACHE=os.path.join(ROOT,"data/cache/pg_uniprot")
os.makedirs(CACHE,exist_ok=True)
rows=list(csv.DictReader(open(PG)))
raw=sorted({r["UniProt_ID"] for r in rows})

def resolve(uid):
    cp=os.path.join(CACHE,uid.replace("/","_")+".json")
    if os.path.exists(cp):
        return json.load(open(cp))
    base=uid.split("_")[0] if "_" in uid else uid
    out={"raw":uid,"accession":None,"name":None}
    for q in (base, uid):
        try:
            with urllib.request.urlopen(f"https://rest.uniprot.org/uniprotkb/{q}.json",timeout=20) as fh:
                d=json.load(fh)
            out.update(accession=d.get("primaryAccession"),name=d.get("uniProtkbId"))
            break
        except Exception:
            pass
    if not out["accession"] and "_" in uid:
        url=("https://rest.uniprot.org/uniprotkb/search?query=id:"
             +urllib.parse.quote(uid)+"&format=json&size=1")
        try:
            with urllib.request.urlopen(url,timeout=20) as fh:
                d=json.load(fh)
            res=d.get("results") or []
            if res: out.update(accession=res[0].get("primaryAccession"),name=res[0].get("uniProtkbId"))
        except Exception:
            pass
    if not out["accession"]:
        gene=base
        url=("https://rest.uniprot.org/uniprotkb/search?query=gene_exact:"
             +urllib.parse.quote(gene)+"&format=json&size=1&fields=accession,id")
        try:
            with urllib.request.urlopen(url,timeout=20) as fh:
                d=json.load(fh)
            res=d.get("results") or []
            if res: out.update(accession=res[0].get("primaryAccession"),name=res[0].get("uniProtkbId"))
        except Exception:
            pass
    json.dump(out,open(cp,"w")); return out

import urllib.parse
with ThreadPoolExecutor(max_workers=8) as ex:
    resolved=list(ex.map(resolve,raw))
acc=sorted({r["accession"] for r in resolved if r["accession"]})
print("resolved",sum(1 for r in resolved if r["accession"]),"/",len(resolved),"unique accessions",len(acc),flush=True)
# SIFTS
m=collections.defaultdict(set)
want=set(acc)
with gzip.open(SIFTS,"rt") as fh:
    for line in fh:
        if line.startswith("#"): continue
        p=line.rstrip("\n").split("\t")
        if len(p)>=3 and p[2] in want: m[p[2]].add(p[0].upper())
pdbs=sorted({x for s in m.values() for x in s})
print("with PDB",len(m),"unique PDB",len(pdbs),flush=True)

GQL="https://data.rcsb.org/graphql"
Q="""query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id
 rcsb_entry_info{polymer_entity_count_protein deposited_polymer_entity_instance_count resolution_combined}
 assemblies{rcsb_id rcsb_assembly_info{polymer_entity_count_protein polymer_entity_instance_count_protein}
  pdbx_struct_assembly{details oligomeric_details oligomeric_count}}}}"""
def batch(ids,no):
    cp=os.path.join(CACHE,f"gql_{no:03d}.json")
    if os.path.exists(cp): return json.load(open(cp))
    for a in range(3):
        try:
            req=urllib.request.Request(GQL,data=json.dumps({"query":Q,"variables":{"ids":ids}}).encode(),
                headers={"Content-Type":"application/json","User-Agent":"quatpack/1.0"})
            with urllib.request.urlopen(req,timeout=120) as fh: d=json.load(fh)
            if d.get("errors"): raise RuntimeError(str(d["errors"])[:200])
            json.dump(d,open(cp,"w")); return d
        except Exception as e:
            if a==2: raise
            time.sleep(2*(a+1))
data={}
for i in range(0,len(pdbs),100):
    d=batch(pdbs[i:i+100],i//100)
    for e in d["data"]["entries"]: data[e["rcsb_id"]]=e
print("entries",len(data),flush=True)

best={}
for pdb,e in data.items():
    for a in e.get("assemblies") or []:
        ai=a.get("rcsb_assembly_info") or {}
        if (ai.get("polymer_entity_count_protein")==1 and
                (ai.get("polymer_entity_instance_count_protein") or 0)>=2):
            aid=a["rcsb_id"].split("-")[-1]
            det=(a.get("pdbx_struct_assembly") or {}).get("details") or ""
            ncopies=int(ai.get("polymer_entity_instance_count_protein") or 0)
            if ncopies>6:
                continue
            # Prefer author-defined assemblies, then dimers, then the smallest
            # higher-order assembly: a 26-mer crystal cage is not a useful
            # benchmark structure for interface mutation scoring.
            score=(0 if "author" in det.lower() else 1, abs(ncopies-2), ncopies)
            if pdb not in best or score<best[pdb][0]:
                best[pdb]=(score,aid,ai.get("polymer_entity_instance_count_protein"),det)
up2pdb=collections.defaultdict(list)
for u,ps in m.items():
    for p in ps:
        if p in best: up2pdb[u].append((p,)+best[p][1:])
assays=[]
for r in rows:
    u=next((x["accession"] for x in resolved if x["raw"]==r["UniProt_ID"]),None)
    hits=up2pdb.get(u,[])
    assays.append({"DMS_id":r["DMS_id"],"UniProt_raw":r["UniProt_ID"],"accession":u,
                   "n_homo_pdb":len(hits),"homo_pdb":hits[0][0] if hits else "",
                   "assembly_id":hits[0][1] if hits else "",
                   "n_copies":hits[0][2] if hits else "",
                   "single_mutants":r["DMS_number_single_mutants"],
                   "seq_len":r["seq_len"],"target_seq":r["target_seq"]})
with open(OUT,"w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=["DMS_id","UniProt_raw","accession","n_homo_pdb","homo_pdb",
        "assembly_id","n_copies","single_mutants","seq_len"],delimiter="\t",extrasaction="ignore")
    w.writeheader(); w.writerows(assays)
n=sum(1 for a in assays if a["n_homo_pdb"]>0)
print(f"assays on homo-oligomeric proteins: {n} / {len(assays)}")
print(f"single mutants in those assays: {sum(int(a['single_mutants']) for a in assays if a['n_homo_pdb']>0)}")
json.dump({"resolved":resolved,"assays":len(assays),"assays_homo":n,
           "single_mutants_homo":sum(int(a['single_mutants']) for a in assays if a['n_homo_pdb']>0)},
          open(os.path.join(ROOT,"results/pg_prescreen_stage1.json"),"w"),indent=1)
