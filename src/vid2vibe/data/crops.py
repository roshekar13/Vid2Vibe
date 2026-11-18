"""Fixed 30-second crop policies (MODEL_TRAINING.md §3 step 7, §15.3).

Crops are computed once, written to the manifest, and never resampled after results
are inspected. Policies:

* ``start``: ``[0, 30)``; the default for benchmark windows.
* ``center``: one crop centered in the video.
* ``evenly_spaced``: ``k`` crops spread evenly from the start to the end of the
  video (``k = 1`` gives the center crop). Crops may overlap only if the video is
  shorter than ``k * 30`` s.

Crop starts are rounded to whole milliseconds so crop IDs are stable.
"""

from __future__ import annotations

from typing import List

from ..common.contracts import ContractError, CropWindow

CROP_SECONDS = 30.0


def crop_id(video_id: str, start_s: float) -> str:
    return f"{video_id}_{int(round(start_s * 1000)):08d}"


def plan_crops(video_id: str, duration_s: float, *, policy: str, count: int = 1,
               crop_seconds: float = CROP_SECONDS) -> List[CropWindow]:
    if duration_s + 1e-6 < crop_seconds:
        raise ContractError(f"{video_id}: duration {duration_s:.3f}s is shorter than a {crop_seconds}s crop")
    slack = max(0.0, duration_s - crop_seconds)
    if policy == "start":
        starts = [0.0]
    elif policy == "center":
        starts = [slack / 2]
    elif policy == "evenly_spaced":
        if count < 1:
            raise ContractError("crop count must be >= 1")
        starts = [slack / 2] if count == 1 else [slack * i / (count - 1) for i in range(count)]
    else:
        raise ContractError(f"unknown crop policy {policy!r}")
    windows = []
    for start in starts:
        start = round(start, 3)
        if start + crop_seconds > duration_s + 1e-6:  # rounding guard
            start = round(max(0.0, duration_s - crop_seconds), 3)
        windows.append(CropWindow(source_id=video_id, start_s=start, duration_s=crop_seconds))
    # Deduplicate (possible for short videos with count > 1)
    unique = {crop_id(w.source_id, w.start_s): w for w in windows}
    return list(unique.values())
