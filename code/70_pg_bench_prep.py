#!/usr/bin/env python3
"""Prepare ProteinGym benchmark structures: assembly and single-chain PDBs."""
import collections, csv, importlib.util, json, os, urllib.request
ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ASM=os.path.join(ROOT,"data/raw/assemblies"); OUT=os.path.join(ROOT,"results/pg_bench")
os.makedirs(OUT,exist_ok=True)
spec=importlib.util.spec_from_file_location("iface",os.path.join(ROOT,"code/03_interface_dRASA.py"))
iface=importlib.util.module_from_spec(spec); spec.loader.exec_module(iface); iface.ASMDIR=ASM
rows=list(csv.DictReader(open(os.path.join(ROOT,"results/pg_bench_manifest.tsv")),delimiter="\t"))
iface.SIFTS_MAP=iface.load_sifts_all(sorted({r["pdb"] for r in rows}))
def fetch(pdb,asm):
    p=os.path.join(ASM,f"{pdb}-assembly{asm}.cif.gz")
    if os.path.exists(p) and os.path.getsize(p)>1000: return p
    urllib.request.urlretrieve(f"https://files.rcsb.org/download/{pdb}-assembly{asm}.cif.gz",p); return p
manifest=[]
for r in rows:
    fetch(r["pdb"],r["assembly_id"])
    res,err=iface.process_entry(r["pdb"],r["assembly_id"],r["accession"])
    if err or not res: print("skip",r["DMS_id"],err); continue
    atoms_rows,summary=res
    atoms_all=iface.read_atom_table(os.path.join(ASM,f"{r['pdb']}-assembly{r['assembly_id']}.cif.gz"))
    # exported chain names and class map
    label_of_auth={}
    for x in atoms_rows:
        label_of_auth.setdefault(x["auth_chain"],x["label_chain"])
    if r["chain"] not in label_of_auth: print("no target chain",r["DMS_id"],r["chain"]); continue
    target_label=label_of_auth[r["chain"]]
    labels=sorted({x["label_chain"] for x in atoms_rows})
    # target first so it is chain A in the single-chain file
    labels=[target_label]+[l for l in labels if l!=target_label]
    names={l:chr(65+i) for i,l in enumerate(labels)}
    asm_pdb=os.path.join(OUT,f"{r['DMS_id']}_assembly.pdb")
    keep={x["label_chain"] for x in atoms_rows}
    atoms=[a for a in atoms_all if a["label_asym"] in keep]
    if len(atoms)>50000: print("too big",r["DMS_id"],len(atoms)); continue
    iface.write_pdb(atoms,names,asm_pdb)
    single_pdb=os.path.join(OUT,f"{r['DMS_id']}_single.pdb")
    atoms_s=[a for a in atoms if a["label_asym"]==target_label]
    iface.write_pdb(atoms_s,{target_label:names[target_label]},single_pdb)
    cls={(names[x["label_chain"]],x["auth_seq"],x["icode"]):x["compartment"] for x in atoms_rows}
    json.dump({"classes":{f"{k[0]}|{k[1]}|{k[2]}":v for k,v in cls.items()},
               "target_chain":names[target_label],"labels":names,"auth_of_label":{v:k for k,v in names.items()},
               "summary":summary},open(os.path.join(OUT,f"{r['DMS_id']}_classes.json"),"w"))
    manifest.append({**r,"assembly_pdb":asm_pdb,"single_pdb":single_pdb,"target_chain":names[target_label]})
    print(r["DMS_id"],"chains",len(names),"target",names[target_label],"core",summary["n_interface_core"],flush=True)
with open(os.path.join(OUT,"manifest.tsv"),"w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=list(manifest[0].keys()),delimiter="\t"); w.writeheader(); w.writerows(manifest)
print("prepared",len(manifest))
