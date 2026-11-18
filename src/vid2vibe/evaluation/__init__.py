"""Evaluation: Sync Gain, onsets, FAD (VGGish), ImageBind, and paired bootstrap statistics."""

from .sync_gain import SyncGainResult, hit_rate, hit_rate_vs_lag, sync_gain

__all__ = ["SyncGainResult", "hit_rate", "hit_rate_vs_lag", "sync_gain"]
