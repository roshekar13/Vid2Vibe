"""Onsets, FAD (VGGish), ImageBind, and bootstrap statistics.

Protocol choices follow the Diff-V2M metric scripts so numbers stay comparable:
FAD uses ``frechet_audio_distance`` VGGish at 16 kHz with ``use_pca=False`` and
``use_activation=False``; ImageBind is the cosine similarity between the vision
embedding of the video window and the audio embedding of the generated window.
Per-file embeddings are kept, so FAD differences can be bootstrapped over videos.
"""

from __future__ import annotations

import importlib.metadata
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..common.contracts import BackendUnavailableError
from .audio import resample, to_mono

ONSET_SAMPLE_RATE = 22_050
ONSET_PARAMS = {"hop_length": 512, "backtrack": False, "units": "time"}  # librosa defaults, frozen
VGGISH_SAMPLE_RATE = 16_000


def detect_onsets(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """librosa onset times (seconds) on mono audio at 22.05 kHz."""
    import librosa

    mono = to_mono(np.atleast_2d(np.asarray(audio, dtype=np.float32)))
    y = resample(mono[None], sample_rate, ONSET_SAMPLE_RATE)[0]
    return np.asarray(librosa.onset.onset_detect(y=y, sr=ONSET_SAMPLE_RATE, **ONSET_PARAMS), dtype=np.float64)


def onset_protocol() -> dict:
    return {"detector": f"librosa=={importlib.metadata.version('librosa')} onset.onset_detect",
            "sample_rate": ONSET_SAMPLE_RATE, **ONSET_PARAMS}


# --------------------------------------------------------------------------------------
# FAD
# --------------------------------------------------------------------------------------


class VGGishEmbedder:
    """Frame-level (0.96 s) VGGish embeddings via ``frechet_audio_distance`` 0.3.4."""

    def __init__(self) -> None:
        try:
            from frechet_audio_distance import FrechetAudioDistance
        except ImportError as exc:
            raise BackendUnavailableError("pip install frechet-audio-distance==0.3.4") from exc
        self._fad = FrechetAudioDistance(model_name="vggish", sample_rate=VGGISH_SAMPLE_RATE, use_pca=False,
                                         use_activation=False, verbose=False)

    def embed(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        mono = to_mono(resample(np.atleast_2d(audio), sample_rate, VGGISH_SAMPLE_RATE))
        # get_embeddings swallows exceptions and silently drops files; embed one file at a
        # time and fail loudly if nothing came back.
        try:
            emb = self._fad.get_embeddings([mono.astype(np.float32)], sr=VGGISH_SAMPLE_RATE)
        except ValueError as exc:  # np.concatenate on an empty list
            raise RuntimeError("VGGish embedding failed (see message printed above)") from exc
        emb = np.asarray(emb, dtype=np.float64)
        if emb.ndim != 2 or emb.shape[0] == 0 or emb.shape[1] != 128:
            raise RuntimeError(f"unexpected VGGish embedding shape {emb.shape}")
        return emb

    @staticmethod
    def protocol() -> dict:
        return {"library": f"frechet_audio_distance=={importlib.metadata.version('frechet_audio_distance')}",
                "model": "vggish", "sample_rate": VGGISH_SAMPLE_RATE, "use_pca": False, "use_activation": False}


def frechet_distance(mu1: np.ndarray, sigma1: np.ndarray, mu2: np.ndarray, sigma2: np.ndarray,
                     eps: float = 1e-6) -> float:
    """``||mu1 - mu2||^2 + Tr(S1 + S2 - 2 (S1 S2)^{1/2})`` (Heusel et al., 2017)."""
    from scipy import linalg

    mu1, mu2 = np.atleast_1d(mu1), np.atleast_1d(mu2)
    sigma1, sigma2 = np.atleast_2d(sigma1), np.atleast_2d(sigma2)
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            raise ValueError(f"imaginary component {np.max(np.abs(covmean.imag))} in sqrtm")
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean))


def fad_from_embeddings(reference: Sequence[np.ndarray], generated: Sequence[np.ndarray]) -> float:
    ref = np.concatenate(list(reference), axis=0)
    gen = np.concatenate(list(generated), axis=0)
    return frechet_distance(ref.mean(0), np.cov(ref, rowvar=False), gen.mean(0), np.cov(gen, rowvar=False))


# --------------------------------------------------------------------------------------
# ImageBind
# --------------------------------------------------------------------------------------

IMAGEBIND_INSTALL = (
    "ImageBind is not installed. On the GPU machine:\n"
    "  pip install --no-deps git+https://github.com/facebookresearch/ImageBind.git\n"
    "  pip install timm==0.9.16 ftfy regex iopath fvcore pytorchvideo==0.1.5 eva-decord\n"
    "The first run downloads imagebind_huge.pth (about 4.5 GB, CC-BY-NC 4.0) to ./.checkpoints/;\n"
    "run it from a working directory outside the repository."
)


class ImageBindScorer:
    """Cosine similarity of ImageBind vision (video window) and audio embeddings."""

    def __init__(self, device: str = "cuda") -> None:
        try:
            from imagebind import data
            from imagebind.models import imagebind_model
            from imagebind.models.imagebind_model import ModalityType
        except ImportError as exc:
            raise BackendUnavailableError(IMAGEBIND_INSTALL) from exc
        import torch

        self._data, self._modality, self.device = data, ModalityType, device
        self.model = imagebind_model.imagebind_huge(pretrained=True).eval().to(device)
        self._torch = torch

    def score(self, video_path: str, audio_path: str) -> float:
        torch, data, M = self._torch, self._data, self._modality
        with torch.no_grad():
            emb = self.model({M.VISION: data.load_and_transform_video_data([video_path], self.device),
                              M.AUDIO: data.load_and_transform_audio_data([audio_path], self.device)})
        return float(torch.nn.functional.cosine_similarity(emb[M.VISION], emb[M.AUDIO], dim=1, eps=1e-6)[0])


# --------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------


def summarize(values: Sequence[float]) -> Dict[str, Optional[float]]:
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": None, "median": None, "std": None, "min": None, "max": None}
    return {"n": int(arr.size), "mean": float(arr.mean()), "median": float(np.median(arr)),
            "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0, "min": float(arr.min()), "max": float(arr.max())}


def paired_bootstrap(a: Sequence[float], b: Sequence[float], *, n_boot: int = 10_000, seed: int = 0,
                     ci: float = 0.95) -> Dict[str, float]:
    """Bootstrap CI of ``mean(a - b)`` over paired items (same videos, same windows)."""
    a_arr, b_arr = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a_arr.shape != b_arr.shape or a_arr.ndim != 1 or a_arr.size < 2:
        raise ValueError("paired bootstrap needs two equal-length 1-D samples with n >= 2")
    diff = a_arr - b_arr
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, diff.size, size=(n_boot, diff.size))].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {"n": int(diff.size), "mean_diff": float(diff.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "ci": ci, "n_boot": n_boot, "excludes_zero": bool(lo > 0 or hi < 0)}


def bootstrap_fad_difference(reference: List[np.ndarray], gen_a: List[np.ndarray], gen_b: List[np.ndarray], *,
                             n_boot: int = 1000, seed: int = 0, ci: float = 0.95,
                             baseline_scale: float = 1.0) -> Dict[str, float]:
    """Bootstrap ``FAD(a) - baseline_scale * FAD(b)`` using paired video resamples."""
    n = len(reference)
    if not (len(gen_a) == len(gen_b) == n) or n < 2:
        raise ValueError("FAD bootstrap needs aligned per-video embeddings for refs and both systems")
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ref = [reference[i] for i in idx]
        diffs.append(fad_from_embeddings(ref, [gen_a[i] for i in idx]) -
                     baseline_scale * fad_from_embeddings(ref, [gen_b[i] for i in idx]))
    diffs = np.asarray(diffs)
    lo, hi = np.quantile(diffs, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    point = fad_from_embeddings(reference, gen_a) - baseline_scale * fad_from_embeddings(reference, gen_b)
    return {"n": n, "fad_diff": float(point), "ci_low": float(lo), "ci_high": float(hi), "ci": ci,
            "n_boot": n_boot, "baseline_scale": baseline_scale, "excludes_zero": bool(lo > 0 or hi < 0)}
