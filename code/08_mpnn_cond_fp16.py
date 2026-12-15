#!/usr/bin/env python3
"""Run ProteinMPNN's conditional-probability mode in fp16 (autocast).

ProteinMPNN does not natively support autocast/half precision, and an 8,820-residue
12-chain assembly exceeds an 8 GB GPU when run in fp32. This wrapper keeps the
upstream code untouched: it imports ProteinMPNN, replaces `conditional_probs`
with a version that runs the same computation under `torch.autocast(float16)`
and returns float32, then runs `protein_mpnn_run.py` with the supplied arguments.

Usage is identical to the original entry point, e.g.

  python code/08_mpnn_cond_fp16.py \
      --pdb_path X.pdb --out_folder out --conditional_probs_only 1 \
      --batch_size 1 --model_name v_48_020 \
      --path_to_model_weights <dir> --seed 37

The wrapper logs its settings so a run can be reproduced."""
import os
import runpy
import sys

import torch

MPNN_DIR = os.environ.get("PROTEINMPNN_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "external/ProteinMPNN"))
sys.path.insert(0, MPNN_DIR)

import protein_mpnn_utils  # noqa: E402

_Model = protein_mpnn_utils.ProteinMPNN
_orig_conditional_probs = _Model.conditional_probs


def _fp16_conditional_probs(self, *args, **kwargs):
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        out = _orig_conditional_probs(self, *args, **kwargs)
    # downstream code does log_softmax / indexing in float32
    if isinstance(out, torch.Tensor):
        return out.float()
    if isinstance(out, (tuple, list)):
        return type(out)(o.float() if isinstance(o, torch.Tensor) else o for o in out)
    return out


_Model.conditional_probs = _fp16_conditional_probs

if __name__ == "__main__":
    entry = os.path.join(MPNN_DIR, "protein_mpnn_run.py")
    print(f"[fp16-wrapper] running {entry}", flush=True)
    print(f"[fp16-wrapper] autocast float16 on conditional_probs", flush=True)
    sys.argv = [entry] + sys.argv[1:]
    runpy.run_path(entry, run_name="__main__")
