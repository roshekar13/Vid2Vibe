"""Evaluate the predeclared D-Temporal versus D-Seq quality margins."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..data.artifacts import save_json
from .metrics import bootstrap_fad_difference, paired_bootstrap


def run(out_root: Path, *, n_boot: int = 1000) -> dict:
    temporal = "d_temporal_modal_s42"
    sequential = "d_seq_modal_s42"
    names = ("ground_truth", temporal, sequential)
    with np.load(out_root / names[0] / "vggish_embeddings.npz") as ref_file, \
         np.load(out_root / names[1] / "vggish_embeddings.npz") as temporal_file, \
         np.load(out_root / names[2] / "vggish_embeddings.npz") as seq_file:
        ids = sorted(ref_file.files)
        if len(ids) != 300 or set(ids) != set(temporal_file.files) or set(ids) != set(seq_file.files):
            raise ValueError("Expected the same 300 benchmark crop IDs for all FAD inputs")
        fad = bootstrap_fad_difference([ref_file[i] for i in ids], [temporal_file[i] for i in ids],
                                       [seq_file[i] for i in ids], n_boot=n_boot, seed=0, baseline_scale=1.10)

    def imagebind_rows(name):
        with (out_root / name / "per_video.jsonl").open() as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        by_id = {row["crop_id"]: row["imagebind"] for row in rows}
        if len(rows) != len(by_id) or set(by_id) != set(ids):
            raise ValueError(f"ImageBind rows do not match benchmark IDs for {name}")
        return by_id

    a, b = imagebind_rows(temporal), imagebind_rows(sequential)
    ib = paired_bootstrap([a[i] for i in ids], [b[i] for i in ids], seed=0)
    report = {
        "contrast": f"{temporal} vs {sequential}",
        "n_common": len(ids),
        "fad": {"quantity": "FAD(D-Temporal) - 1.10 * FAD(D-Seq)",
                **fad, "upper_bound_at_most_zero": fad["ci_high"] <= 0},
        "imagebind": {"quantity": "ImageBind(D-Temporal) - ImageBind(D-Seq)",
                      **ib, "lower_bound_at_least_minus_0_01": ib["ci_low"] >= -0.01},
        "note": "Predeclared margins; bootstrap intervals are conditional on these trained models.",
    }
    save_json(out_root / "non_degradation_d_temporal_vs_d_seq.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", required=True, type=Path)
    parser.add_argument("--fad-boot", type=int, default=1000)
    args = parser.parse_args()
    print(json.dumps(run(args.out_root, n_boot=args.fad_boot), indent=1))


if __name__ == "__main__":
    main()
