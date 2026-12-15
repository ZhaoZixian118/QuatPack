#!/usr/bin/env python3
"""Download the selected biological assemblies from RCSB.

Input : results/entry_assembly_catalog.tsv
Output: data/raw/assemblies/<PDB>-assembly<N>.cif.gz
        results/assembly_download_manifest.tsv (bytes, sha256, status)

Only the assembly selected by code/01 is downloaded. Existing valid files are
skipped, so an interrupted run can be restarted."""
from __future__ import annotations

import concurrent.futures as cf
import csv
import gzip
import hashlib
import os
import sys
import threading
import time
import urllib.error
import urllib.request

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CATALOG = os.path.join(ROOT, "results/entry_assembly_catalog.tsv")
OUTDIR = os.path.join(ROOT, "data/raw/assemblies")
MANIFEST = os.path.join(ROOT, "results/assembly_download_manifest.tsv")
URL = "https://files.rcsb.org/download/{pdb}-assembly{asm}.cif.gz"

WORKERS = 6
lock = threading.Lock()


def sha256_of(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def check_cif(path):
    """Return (ok, n_atom_rows, n_chains) or raise."""
    n_atom = 0
    chains = set()
    in_atoms = False
    with gzip.open(path, "rt", errors="replace") as fh:
        for line in fh:
            if line.startswith("_atom_site."):
                in_atoms = True
                continue
            if in_atoms:
                if line.startswith("#"):
                    break
                if line.startswith("ATOM") or line.startswith("HETATM"):
                    n_atom += 1
                    parts = line.split()
                    if len(parts) > 6:
                        chains.add(parts[6])
    return n_atom, len(chains)


def fetch(row):
    pdb, asm = row["pdb"], row["assembly_id"]
    url = URL.format(pdb=pdb, asm=asm)
    dest = os.path.join(OUTDIR, f"{pdb}-assembly{asm}.cif.gz")
    rec = {"pdb": pdb, "assembly_id": asm, "url": url, "bytes": 0,
           "sha256": "", "http_code": 0, "n_atom_rows": 0, "n_chains": 0,
           "status": "", "note": ""}

    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        try:
            n_atom, n_chain = check_cif(dest)
            rec.update(bytes=os.path.getsize(dest), sha256=sha256_of(dest),
                       http_code=200, n_atom_rows=n_atom, n_chains=n_chain,
                       status="ok", note="cached")
            return rec
        except Exception:
            os.remove(dest)  # corrupt leftover

    tmp = dest + ".part"
    last = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "quatpack/1.0"})
            with urllib.request.urlopen(req, timeout=90) as resp, open(tmp, "wb") as out:
                rec["http_code"] = resp.status
                while True:
                    block = resp.read(1 << 18)
                    if not block:
                        break
                    out.write(block)
            n_atom, n_chain = check_cif(tmp)
            if n_atom == 0:
                raise RuntimeError("assembly CIF parsed but no ATOM rows")
            os.replace(tmp, dest)
            rec.update(bytes=os.path.getsize(dest), sha256=sha256_of(dest),
                       n_atom_rows=n_atom, n_chains=n_chain, status="ok")
            return rec
        except urllib.error.HTTPError as exc:
            last = f"HTTP {exc.code}"
            rec["http_code"] = exc.code
            if exc.code in (404, 403, 410):
                break  # retrying will not help
            time.sleep(2 * (attempt + 1))
        except Exception as exc:  # noqa: BLE001
            last = str(exc)[:120]
            time.sleep(2 * (attempt + 1))
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    rec["status"] = "failed"
    rec["note"] = last or "unknown"
    return rec


def load_done():
    done = set()
    if os.path.exists(MANIFEST):
        with open(MANIFEST) as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                if r["status"] == "ok":
                    done.add((r["pdb"], r["assembly_id"]))
    return done


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    if not os.path.exists(CATALOG):
        sys.exit(f"missing {CATALOG}; run code/01_homo_assembly_index.py first")

    with open(CATALOG) as fh:
        todo = list(csv.DictReader(fh, delimiter="\t"))
    done = load_done()
    todo = [r for r in todo if (r["pdb"], r["assembly_id"]) not in done]
    print(f"entries in catalog: {len(todo) + len(done)}  already ok: {len(done)}  to fetch: {len(todo)}",
          flush=True)
    if not todo:
        return

    fields = ["pdb", "assembly_id", "url", "bytes", "sha256", "http_code",
              "n_atom_rows", "n_chains", "status", "note"]
    new_file = not os.path.exists(MANIFEST)
    mf = open(MANIFEST, "a", newline="")
    writer = csv.DictWriter(mf, fieldnames=fields, delimiter="\t")
    if new_file:
        writer.writeheader()

    t0 = time.time()
    ok = fail = 0
    with cf.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(fetch, r): r for r in todo}
        for i, fut in enumerate(cf.as_completed(futures), 1):
            rec = fut.result()
            with lock:
                writer.writerow(rec)
                mf.flush()
            if rec["status"] == "ok":
                ok += 1
            else:
                fail += 1
                print(f"  FAILED {rec['pdb']}-{rec['assembly_id']}: {rec['note']}", flush=True)
            if i % 25 == 0 or i == len(todo):
                rate = i / max(time.time() - t0, 1e-6)
                print(f"  {i}/{len(todo)}  ok={ok} fail={fail}  {rate:.1f}/s", flush=True)
    mf.close()
    print(f"done: ok={ok} fail={fail} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
