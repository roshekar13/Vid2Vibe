#!/usr/bin/env bash
# E1 (Sync Gain validation on V2M-bench ground truth), CPU only, as run for the midway summary.
# Uses the unmodified repository pipeline under src/ plus midway_docs/scripts/e1_controls.py.
# Protocol: midway_docs/results/E1_PROTOCOL.md (frozen before any computation).
#
# A scratch data root keeps the real data root untouched: the repository's `prepare splits`
# freezes splits.json and refuses to change it later, and the real split must wait for the
# training media. The scratch root symlinks the real benchmark media and ID lists.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
REAL_ROOT="${REAL_ROOT:-$HOME/vid2vibe_data}"
export VID2VIBE_DATA_ROOT="${REAL_ROOT}/midway_e1/root"
PY="${PY:-$REAL_ROOT/envs/vid2vibe/bin/python}"
OUT="${REAL_ROOT}/midway_e1/outputs"
export PYTHONPATH="$REPO/src"   # midway_docs/scripts/*.py import the unmodified vid2vibe package
cd "$REPO/src"

# 1. Scratch root with symlinks (idempotent)
mkdir -p "$VID2VIBE_DATA_ROOT/v2m_bench" "$VID2VIBE_DATA_ROOT/v2m_train/manifests" "$VID2VIBE_DATA_ROOT/v2m_train/raw"
ln -sfn "$REAL_ROOT/v2m_metadata" "$VID2VIBE_DATA_ROOT/v2m_metadata"
ln -sfn "$REAL_ROOT/v2m_bench/video" "$VID2VIBE_DATA_ROOT/v2m_bench/video"
ln -sfn "$REAL_ROOT/v2m_bench/audio" "$VID2VIBE_DATA_ROOT/v2m_bench/audio"
ln -sfn "$REAL_ROOT/v2m_train/raw/validation" "$VID2VIBE_DATA_ROOT/v2m_train/raw/validation"
for f in train_candidate_ids.txt validation_ids.txt validation_replacement_ids.txt; do
  ln -sfn "$REAL_ROOT/v2m_train/manifests/$f" "$VID2VIBE_DATA_ROOT/v2m_train/manifests/$f"
done

# 2. Split and benchmark manifest (scratch only; benchmark windows [0, 29.954) s)
"$PY" -m vid2vibe.data.prepare splits || true      # refuses to overwrite once frozen
"$PY" -m vid2vibe.data.prepare manifests

# 3. TransNet V2 cuts for all 300 benchmark videos, CPU (MPS lacks avg_pool3d), 4 shards
"$PY" - <<'EOF' > "$REAL_ROOT/midway_e1/shards.txt"
import json, os
root = os.environ["VID2VIBE_DATA_ROOT"]
ids = [json.loads(l)["video_id"] for l in open(f"{root}/v2m_train/manifests/vid2vibe/bench.jsonl")]
for k in range(4):
    print(",".join(ids[k::4]))
EOF
mkdir -p "$REAL_ROOT/midway_e1/logs"
k=0
while read -r shard; do
  "$PY" -m vid2vibe.data.prepare cuts --split bench "--ids=$shard" --device cpu \
    > "$REAL_ROOT/midway_e1/logs/cuts_shard$k.log" 2>&1 &
  k=$((k + 1))
done < "$REAL_ROOT/midway_e1/shards.txt"
wait
"$PY" -m vid2vibe.data.prepare cuts --split bench --device cpu   # sweep: must report done=0 failed=0

# 4. Ground-truth Sync Gain with the repository CLI (per-video JSONL + aggregate)
"$PY" -m vid2vibe.evaluation.evaluate score --system ground_truth --metrics sync_gain --out-root "$OUT/metrics"

# 5. Shifted and mismatched controls, paired bootstrap, summary CSVs (cross-checked against step 4)
"$PY" "$REPO/midway_docs/scripts/e1_controls.py" --out-dir "$OUT/e1" --summary-dir "$REPO/midway_docs/results" \
  --metrics-dir "$OUT/metrics"

# 6. Figure 2 (needs numpy + matplotlib; the project env has no matplotlib)
python3 -I "$REPO/midway_docs/scripts/plot_e1.py" "$REPO/midway_docs/results" "$REPO/midway_docs/figures/e1_sync_gain.pdf"

# 7. ImageBind reference rows (protocol Addendum A): windows in the project env, scoring in a
#    separate env (~/vid2vibe_data/envs/imagebind_midway; see logs/imagebind_install.log)
"$PY" "$REPO/midway_docs/scripts/ib_prepare_windows.py" --out-dir "$OUT/imagebind/windows"
IB_PY="$REAL_ROOT/envs/imagebind_midway/bin/python"
mkdir -p "$REAL_ROOT/midway_e1/imagebind_work"
( cd "$REAL_ROOT/midway_e1/imagebind_work" && "$IB_PY" "$REPO/midway_docs/scripts/ib_score.py" \
    --windows "$OUT/imagebind/windows/index.json" --out-dir "$OUT/imagebind" \
    --summary-dir "$REPO/midway_docs/results" --device cpu )

# 8. Numbers for the PDF, bibliography, and the build (system python3; standard library only)
python3 -I "$REPO/midway_docs/scripts/make_numbers.py" "$REPO/midway_docs/results"
python3 -I "$REPO/midway_docs/scripts/make_bib.py" "$REPO/midway_docs/refs.bib"
( cd "$REPO/midway_docs" && latexmk -pdf midway.tex )
