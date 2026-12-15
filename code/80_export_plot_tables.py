#!/usr/bin/env python3
"""Export lightweight plotting tables for the figure scripts.

Reads existing result tables and writes plotting-ready TSV files into
``results/plot_tables/``:

1. ``plot_compartment_shift.tsv`` (optional per-cluster shifts)
2. ``plot_energy_decomp_cluster.tsv`` (cluster medians and IQR per energy term)
3. ``plot_geometry_paired.tsv`` (paired shape complementarity, packing
   density, and buried area for strict-QC pairs)
4. ``plot_shortlist_topk.tsv`` (cluster-level Top-K interface-core excess)

Tables are skipped with a ``[SKIP]`` message when an upstream file is absent."""
from __future__ import annotations

import argparse
import collections
import csv
import os
import statistics
import sys
from pathlib import Path
from typing import Iterable, Optional

import numpy as np


DEFAULT_LOCAL_REPO = Path(__file__).resolve().parent.parent


def resolve_repo_root(cli_root: Optional[str]) -> Path:
    """Locate the full repository root from CLI, env var, or known candidates."""
    if cli_root:
        return Path(cli_root).expanduser().resolve()
    env_root = os.environ.get("QUATPACK_REPO_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()

    kit_root = Path(__file__).resolve().parent.parent
    candidates = [
        DEFAULT_LOCAL_REPO,
        kit_root,
        Path.cwd(),
    ]
    for cand in candidates:
        if (cand / "results").is_dir():
            return cand.resolve()
    return kit_root.resolve()


def find_first_existing(paths: Iterable[Path]) -> Optional[Path]:
    """Return the first existing file from a list of candidate paths."""
    for p in paths:
        if p.is_file():
            return p
    return None


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def write_tsv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def load_cluster_map(repo_root: Path) -> tuple[dict[str, tuple[str, str]], dict[str, str]]:
    """Load PDB -> (protein_id, uniprot) and UniProt -> 30%-identity cluster maps."""
    link_path = repo_root / "results" / "enzyme_homo_link.tsv"
    clu_path = repo_root / "data" / "derived" / "clusters_30pct.tsv"

    link: dict[str, tuple[str, str]] = {}
    clu: dict[str, str] = {}

    if link_path.is_file():
        for r in read_tsv(link_path):
            pdb = r.get("pdb", "").strip()
            if pdb:
                link[pdb] = (r.get("protein_id", "").strip(), r.get("uniprot", "").strip())

    if clu_path.is_file():
        with clu_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 2:
                    clu[parts[0]] = parts[0]
                    clu[parts[1]] = parts[0]

    return link, clu


def map_cluster(
    pdb: str,
    link: dict[str, tuple[str, str]],
    clu: dict[str, str],
    fallback_uniprot: str = "",
) -> str:
    uniprot = link.get(pdb, ("", fallback_uniprot))[1] or fallback_uniprot
    return clu.get(uniprot, pdb or uniprot)


def _safe_float(val: Optional[str]) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except ValueError:
        return None


def _load_strict_qc_pairs(pyro_path: Path) -> dict[tuple[str, str], dict[str, dict[str, str]]]:
    """Load strict-QC paired Rosetta rows (qcm_pass == 1, both contexts), matching 50_extra_stats.py."""
    per: dict[tuple[str, str], dict[str, dict[str, str]]] = collections.defaultdict(dict)
    for r in read_tsv(pyro_path):
        if r.get("ddg") and r.get("qcm_pass") == "1":
            per[(r["pdb"], r["model"])][r["context"]] = r
    return {k: v for k, v in per.items() if "single" in v and "assembly" in v}


# ---------------------------------------------------------------------------
# Table 1: plot_compartment_shift.tsv (Fig 2 cluster rainclouds)
# ---------------------------------------------------------------------------
def export_compartment_shift(
    repo_root: Path,
    out_dir: Path,
    link: dict[str, tuple[str, str]],
    clu: dict[str, str],
) -> tuple[str, str]:
    """Export per-cluster assembly-minus-single polarity shifts for 82_build_fig2_geometry.py."""
    res = repo_root / "results"
    mpnn_src = find_first_existing([
        res / "polarity_shifts.tsv",
        res / "compartment_shifts.tsv",
        res / "mpnn_polarity_shifts.tsv",
        res / "mpnn_compartment_summary.tsv",
    ])
    esmif_src = find_first_existing([
        res / "esmif_polarity.tsv",
        res / "esmif_shifts.tsv",
        res / "esmif_compartment_shifts.tsv",
    ])

    if mpnn_src is None and esmif_src is None:
        return (
            "SKIP",
            "Missing upstream polarity tables (expected results/polarity_shifts.tsv "
            "or results/esmif_polarity.tsv)",
        )

    grouped: dict[tuple[str, str, str], list[float]] = collections.defaultdict(list)

    def ingest(path: Path, default_model: str) -> None:
        for r in read_tsv(path):
            model = (r.get("model") or r.get("Model") or default_model).strip()
            comp = (
                r.get("compartment")
                or r.get("Compartment")
                or r.get("region")
                or ""
            ).strip().lower().replace("_", " ")
            comp = {"buried interior": "monomer core", "interior": "monomer core"}.get(comp, comp)
            if not comp:
                continue
            shift = _safe_float(
                r.get("shift")
                or r.get("delta_log_ratio")
                or r.get("delta_ln_ratio")
                or r.get("assembly_minus_single")
            )
            if shift is None:
                a_val = _safe_float(r.get("assembly_log_ratio") or r.get("assembly"))
                s_val = _safe_float(r.get("single_log_ratio") or r.get("single"))
                if a_val is not None and s_val is not None:
                    shift = a_val - s_val
            if shift is None:
                continue

            cluster_id = r.get("cluster_id") or r.get("cluster")
            if not cluster_id:
                cluster_id = map_cluster(
                    r.get("pdb", "").strip(),
                    link,
                    clu,
                    fallback_uniprot=r.get("uniprot", "").strip(),
                )
            grouped[(cluster_id, model, comp)].append(shift)

    if mpnn_src is not None:
        ingest(mpnn_src, "ProteinMPNN")
    if esmif_src is not None:
        ingest(esmif_src, "ESM-IF1")

    if not grouped:
        return ("SKIP", "Upstream polarity files found but no valid shift rows parsed")

    out_rows = []
    for (cluster_id, model, comp), vals in sorted(grouped.items()):
        out_rows.append({
            "cluster_id": cluster_id,
            "model": model,
            "compartment": comp,
            "shift": f"{statistics.median(vals):.6f}",
            "n_entries": len(vals),
        })

    out_path = out_dir / "plot_compartment_shift.tsv"
    write_tsv(out_path, ["cluster_id", "model", "compartment", "shift", "n_entries"], out_rows)
    return ("OK", f"{len(out_rows)} cluster rows -> {out_path.name}")


# ---------------------------------------------------------------------------
# Table 2: plot_energy_decomp_cluster.tsv (Fig 3a cluster median + IQR)
# ---------------------------------------------------------------------------
def export_energy_decomp_cluster(
    repo_root: Path,
    out_dir: Path,
    link: dict[str, tuple[str, str]],
    clu: dict[str, str],
) -> tuple[str, str]:
    """Export cluster-level median & IQR (q25, q75) of binding energy terms for 83_build_fig3_mechanism.py."""
    res = repo_root / "results"
    pyro_path = res / "pyrosetta_decomp.tsv"
    bind_path = res / "energy_binding_decomposition.tsv"

    missing = [p.name for p in (pyro_path, bind_path) if not p.is_file()]
    if missing:
        return ("SKIP", f"Missing upstream Rosetta file(s): {', '.join(missing)}")

    pairs = _load_strict_qc_pairs(pyro_path)
    bdper: dict[tuple[str, str], dict[str, dict[str, str]]] = collections.defaultdict(dict)
    for r in read_tsv(bind_path):
        bdper[(r["pdb"], r["model"])][r["context"]] = r

    terms = (
        "dg_iam",
        "rigid_sum",
        "repack_residual",
        "fa_sol_lk",
        "fa_atr",
        "fa_rep",
        "fa_elec",
        "hbond",
    )
    out_rows = []
    for term in terms:
        by_clu: dict[str, list[float]] = collections.defaultdict(list)
        for (pdb, model), ctx_map in bdper.items():
            if (pdb, model) not in pairs:
                continue
            if "single" in ctx_map and "assembly" in ctx_map:
                vs = _safe_float(ctx_map["single"].get(term))
                va = _safe_float(ctx_map["assembly"].get(term))
                if vs is not None and va is not None:
                    by_clu[map_cluster(pdb, link, clu)].append(vs - va)
        clu_meds = np.asarray([statistics.median(v) for v in by_clu.values() if v], dtype=float)
        if clu_meds.size == 0:
            continue
        q25, med, q75 = np.percentile(clu_meds, [25.0, 50.0, 75.0])
        out_rows.append({
            "term": term,
            "n_clusters": int(clu_meds.size),
            "median": f"{med:.4f}",
            "q25": f"{q25:.4f}",
            "q75": f"{q75:.4f}",
        })

    out_path = out_dir / "plot_energy_decomp_cluster.tsv"
    write_tsv(out_path, ["term", "n_clusters", "median", "q25", "q75"], out_rows)
    return ("OK", f"{len(out_rows)} terms -> {out_path.name}")


# ---------------------------------------------------------------------------
# Table 3: plot_geometry_paired.tsv (Fig 3b paired sc / packstat / dSASA)
# ---------------------------------------------------------------------------
def export_geometry_paired(
    repo_root: Path,
    out_dir: Path,
    link: dict[str, tuple[str, str]],
    clu: dict[str, str],
) -> tuple[str, str]:
    """Export paired sc_value, packstat, and dSASA on strict-QC pairs for 83_build_fig3_mechanism.py."""
    res = repo_root / "results"
    pyro_path = res / "pyrosetta_decomp.tsv"
    geom_path = res / "sc_value.tsv"

    missing = [p.name for p in (pyro_path, geom_path) if not p.is_file()]
    if missing:
        return ("SKIP", f"Missing upstream geometry file(s): {', '.join(missing)}")

    pairs = _load_strict_qc_pairs(pyro_path)
    gper: dict[tuple[str, str], dict[str, dict[str, str]]] = collections.defaultdict(dict)
    for r in read_tsv(geom_path):
        gper[(r["pdb"], r["model"])][r["context"]] = r

    out_rows = []
    for (pdb, model) in sorted(pairs):
        gm = gper.get((pdb, model), {})
        if "assembly" not in gm or "single" not in gm:
            continue
        ga, gs = gm["assembly"], gm["single"]
        out_rows.append({
            "pdb": pdb,
            "model": model,
            "cluster_id": map_cluster(pdb, link, clu),
            "sc_assembly": ga.get("sc_value", ""),
            "sc_single": gs.get("sc_value", ""),
            "packstat_assembly": ga.get("packstat", ""),
            "packstat_single": gs.get("packstat", ""),
            "dSASA_assembly": ga.get("dSASA", ""),
            "dSASA_single": gs.get("dSASA", ""),
        })

    out_path = out_dir / "plot_geometry_paired.tsv"
    write_tsv(
        out_path,
        [
            "pdb", "model", "cluster_id",
            "sc_assembly", "sc_single",
            "packstat_assembly", "packstat_single",
            "dSASA_assembly", "dSASA_single",
        ],
        out_rows,
    )
    return ("OK", f"{len(out_rows)} pairs -> {out_path.name}")


# ---------------------------------------------------------------------------
# Table 4: plot_shortlist_topk.tsv (Fig 4a Top-K shortlist enrichment)
# ---------------------------------------------------------------------------
_CANON_MODEL = {
    "proteinmpnn": "ProteinMPNN",
    "solublempnn": "SolubleMPNN",
    "esm-if1": "ESM-IF1",
    "esmif1": "ESM-IF1",
    "esmif": "ESM-IF1",
}


def _canon_model(name: str, default: str) -> str:
    key = (name or "").strip().lower().replace(" ", "").replace("_", "-")
    return _CANON_MODEL.get(key, _CANON_MODEL.get(key.replace("-", ""), (name or default).strip()))


def _fmt_p_latex(p: float, dagger: bool = False) -> str:
    """Format a p-value the way Figure 4a renders it (mathtext)."""
    if p is None or not np.isfinite(p) or p <= 0:
        return ""
    # Convention matches Note S6: MPNN p-values below 1e-2 switch to scientific
    # notation, ESM-IF1 stays decimal down to 1e-3 (0.008, 0.015).
    threshold = 1e-3 if dagger else 1e-2
    if p >= threshold:
        body = f"{p:.3f}"
        return rf"${body}^\dagger$" if dagger else rf"${body}$"
    exp = int(np.floor(np.log10(p)))
    mant = p / 10.0 ** exp
    exp_txt = f"{exp}" + ("\\dagger" if dagger else "")
    return rf"${mant:.1f}\times 10^{{{exp_txt}}}$"


def _one_sample_wilcoxon(vals: list[float], two_sided: bool) -> float:
    """One-sample Wilcoxon of cluster medians against zero (matches Note S6)."""
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        return float("nan")
    vals = [v for v in vals if np.isfinite(v)]
    if len(vals) < 5 or all(abs(v) < 1e-12 for v in vals):
        return float("nan")
    alt = "two-sided" if two_sided else "greater"
    try:
        return float(wilcoxon(vals, alternative=alt).pvalue)
    except ValueError:
        return float("nan")


def export_shortlist_topk(
    repo_root: Path,
    out_dir: Path,
    link: dict[str, tuple[str, str]],
    clu: dict[str, str],
) -> tuple[str, str]:
    """Export cluster-level Top-K (10/20/50) excess for 84_build_fig4_translational.py.

    Primary sources:
      results/topk_cluster_stats.tsv  (ProteinMPNN + SolubleMPNN, has cluster column)
      results/esmif_topk.tsv          (ESM-IF1; cluster resolved via SIFTS map)
    Statistics follow Note S6: cluster medians of the unique-position excess, tested
    against zero with a one-sample Wilcoxon (one-sided "greater" for the MPNN models,
    two-sided for ESM-IF1, which has fewer structures).
    """
    res = repo_root / "results"
    stats_src = res / "topk_cluster_stats.tsv"
    esmif_src = find_first_existing([
        res / "esmif_topk.tsv",
        res / "esmif_shortlist.tsv",
    ])

    if not stats_src.is_file() and esmif_src is None:
        return (
            "SKIP",
            "Missing upstream shortlist tables (expected results/topk_cluster_stats.tsv "
            "or results/esmif_topk.tsv)",
        )

    # (model, k, context) -> {cluster_id: [per-structure excess, ...]}
    grouped: dict[tuple[str, int, str], dict[str, list[float]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )

    def add(model: str, k_int: int, cluster_id: str, single: float, assembly: float) -> None:
        grouped[(model, k_int, "single")][cluster_id].append(single)
        grouped[(model, k_int, "assembly")][cluster_id].append(assembly)

    if stats_src.is_file():
        for r in read_tsv(stats_src):
            k_val = _safe_float(r.get("K") or r.get("k"))
            s_val = _safe_float(r.get("single_excess_unique") or r.get("single_excess"))
            a_val = _safe_float(r.get("assembly_excess_unique") or r.get("assembly_excess"))
            cid = (r.get("cluster") or r.get("cluster_id") or "").strip()
            if k_val is None or s_val is None or a_val is None or not cid:
                continue
            add(_canon_model(r.get("model", ""), "ProteinMPNN"), int(k_val), cid, s_val, a_val)

    if esmif_src is not None:
        for r in read_tsv(esmif_src):
            k_val = _safe_float(r.get("K") or r.get("k"))
            s_val = _safe_float(r.get("single_excess") or r.get("excess_single"))
            a_val = _safe_float(r.get("assembly_excess") or r.get("excess_assembly"))
            if k_val is None or s_val is None or a_val is None:
                continue
            pdb = (r.get("pdb") or "").strip()
            if not pdb:
                continue
            add("ESM-IF1", int(k_val), map_cluster(pdb, link, clu), s_val, a_val)

    if not grouped:
        return ("SKIP", "Upstream shortlist files found but no valid excess rows parsed")

    order = {"ProteinMPNN": 0, "SolubleMPNN": 1, "ESM-IF1": 2}
    out_rows = []
    for (model, k_int), _ in sorted(
        {(m, k): None for (m, k, _c) in grouped}.items(),
        key=lambda kv: (order.get(kv[0][0], 9), kv[0][1]),
    ):
        single_by_cluster = grouped.get((model, k_int, "single"), {})
        assembly_by_cluster = grouped.get((model, k_int, "assembly"), {})
        if not single_by_cluster or not assembly_by_cluster:
            continue
        s_med = [statistics.median(v) for v in single_by_cluster.values()]
        a_med = [statistics.median(v) for v in assembly_by_cluster.values()]
        is_esm = model == "ESM-IF1"
        p_val = _one_sample_wilcoxon(s_med, two_sided=is_esm)
        out_rows.append({
            "model": model,
            "n_label": "n = 100" if is_esm else "n = 736",
            "k": k_int,
            "single_excess": f"{statistics.median(s_med):.4f}",
            "assembly_excess": f"{statistics.median(a_med):.4f}",
            "p_str": _fmt_p_latex(p_val, dagger=is_esm),
            "two_sided": "true" if is_esm else "false",
        })

    out_path = out_dir / "plot_shortlist_topk.tsv"
    write_tsv(
        out_path,
        ["model", "n_label", "k", "single_excess", "assembly_excess", "p_str", "two_sided"],
        out_rows,
    )
    return ("OK", f"{len(out_rows)} model-K rows -> {out_path.name}")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export plotting-ready TSV tables from result files."
    )
    parser.add_argument(
        "--repo-root",
        default=None,
        help="Path to the repository root (default: auto-detect).",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Destination directory for plot_tables (default: <repo-root>/results/plot_tables).",
    )
    args = parser.parse_args(argv)

    repo_root = resolve_repo_root(args.repo_root)
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else (repo_root / "results" / "plot_tables")

    print(f"[80_export_plot_tables] repo_root = {repo_root}")
    print(f"[80_export_plot_tables] out_dir   = {out_dir}")

    link, clu = load_cluster_map(repo_root)
    tasks = [
        ("1. plot_compartment_shift.tsv", lambda: export_compartment_shift(repo_root, out_dir, link, clu)),
        ("2. plot_energy_decomp_cluster.tsv", lambda: export_energy_decomp_cluster(repo_root, out_dir, link, clu)),
        ("3. plot_geometry_paired.tsv", lambda: export_geometry_paired(repo_root, out_dir, link, clu)),
        ("4. plot_shortlist_topk.tsv", lambda: export_shortlist_topk(repo_root, out_dir, link, clu)),
    ]

    exported = 0
    skipped = 0
    for label, fn in tasks:
        status, msg = fn()
        print(f"  [{status:4s}] {label:<34s} | {msg}")
        if status == "OK":
            exported += 1
        else:
            skipped += 1

    print(f"[80_export_plot_tables] Done: {exported} exported, {skipped} skipped (missing upstream files).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
