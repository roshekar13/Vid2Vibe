"""Heavyweight, offline feature extractors (run by ``vid2vibe.data.prepare``, never in training).

| Extractor | Tool | Output |
|---|---|---|
| CLIP sequence and global | ``openai/clip-vit-base-patch32`` (transformers) | ``[60, 512]``, ``[32, 512]``, L2-normalized |
| Scene cuts | TransNet V2 (``transnetv2-pytorch`` 1.0.5, bundled weights) | cut times (s) over the whole video |
| Motion | RAFT-small (torchvision ``Raft_Small_Weights.C_T_V2``) | 8 FPS log mean flow speed over the whole video |
| Speech removal | Demucs ``htdemucs`` two-stem | ``no_vocals`` stem, 44.1 kHz stereo |
| Latents | Frozen Stable Audio Open VAE | ``[64, 645]`` float16 |

Model weights are fetched by their libraries into the user cache (outside the repo)
on first use. Each extractor records its name and settings in artifact metadata.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

from ..common import contracts as C
from .media import MediaError, decode_audio, decode_frames, probe

CLIP_MODEL = "openai/clip-vit-base-patch32"
CLIP_SIZE = 224
MOTION_SIZE = (256, 144)  # width, height; divisible by 8 as RAFT requires
TARGET_LUFS = -20.0
PEAK_LIMIT = 0.99


def resolve_device(device: str = "auto") -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# --------------------------------------------------------------------------------------
# CLIP
# --------------------------------------------------------------------------------------


class ClipFeatureExtractor:
    """CLIP image embeddings for the D-Seq/D-Temporal sequence and the D-Global frames."""

    def __init__(self, model_name: str = CLIP_MODEL, device: str = "auto") -> None:
        from transformers import CLIPModel

        self.model_name = model_name
        self.device = resolve_device(device)
        self.model = CLIPModel.from_pretrained(model_name).eval().to(self.device)
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=self.device).view(1, 3, 1, 1)

    @property
    def dim(self) -> int:
        return int(self.model.config.projection_dim)

    @torch.no_grad()
    def embed(self, frames: np.ndarray) -> np.ndarray:
        """``[N, 224, 224, 3]`` uint8 -> ``[N, D]`` L2-normalized float32."""
        if frames.ndim != 4 or frames.shape[1:] != (CLIP_SIZE, CLIP_SIZE, 3):
            raise C.ShapeError(f"CLIP expects [N, {CLIP_SIZE}, {CLIP_SIZE}, 3] frames, got {frames.shape}")
        pixels = torch.from_numpy(frames).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        pixels = (pixels - self.mean) / self.std
        features = self.model.get_image_features(pixel_values=pixels)
        if not isinstance(features, torch.Tensor):  # some transformers versions wrap the output
            features = getattr(features, "image_embeds", None) or features.pooler_output
        features = torch.nn.functional.normalize(features.float(), dim=-1)
        return features.cpu().numpy()

    def _frames(self, video: Path, start_s: float, count: int, rate_hz: float) -> np.ndarray:
        # Sample at bin centers: the fps filter emits frames at start + k / rate.
        first = start_s + 0.5 / rate_hz
        frames = decode_frames(
            video, start_s=first, duration_s=count / rate_hz, fps=rate_hz, size=(CLIP_SIZE, CLIP_SIZE),
            max_frames=count, crop_square=True, preserve_eof_frame=True,
        )
        if frames.shape[0] < count:
            raise MediaError(f"{video}: decoded {frames.shape[0]} of {count} frames from {start_s:.3f}s")
        return frames

    def sequence(self, video: Path, crop: C.CropWindow) -> np.ndarray:
        return self.embed(self._frames(video, crop.start_s, C.SEQ_CLIP_TOKENS, C.SEQ_CLIP_FPS))

    def global_frames(self, video: Path, crop: C.CropWindow) -> np.ndarray:
        return self.embed(self._frames(video, crop.start_s, C.GLOBAL_CLIP_FRAMES, C.GLOBAL_CLIP_FRAMES / crop.duration_s))

    def meta(self) -> Dict[str, object]:
        return {"extractor": self.model_name, "image_size": CLIP_SIZE, "resize": "short-side + center crop",
                "normalized": "l2", "frame_convention": "center"}


# --------------------------------------------------------------------------------------
# Scene cuts (TransNet V2)
# --------------------------------------------------------------------------------------


class CutDetector:
    """TransNet V2 shot-boundary detection; a cut time is the first frame of the new shot."""

    def __init__(self, threshold: float = 0.5, device: str = "cpu") -> None:
        from transnetv2_pytorch import TransNetV2

        self.threshold = float(threshold)
        self.model = TransNetV2(device=str(device))

    @torch.no_grad()
    def detect(self, video: Path) -> Dict[str, object]:
        info = probe(video)
        if not info.fps:
            raise MediaError(f"{video}: unknown frame rate")
        _, single, _ = self.model.predict_video(str(video), quiet=True)
        probs = single.detach().cpu().numpy().reshape(-1)
        scenes = self.model.predictions_to_scenes(probs, threshold=self.threshold)
        cut_frames = [int(start) for start, _ in scenes[1:]]
        return {
            "cut_times_s": [frame / info.fps for frame in cut_frames],
            "cut_frames": cut_frames,
            "fps": info.fps,
            "num_frames": int(probs.shape[0]),
            "duration_s": info.duration_s,
            "detector": "transnetv2-pytorch==1.0.5",
            "threshold": self.threshold,
            "time_convention": "first frame of the new shot / avg_frame_rate",
        }


# --------------------------------------------------------------------------------------
# Motion (RAFT)
# --------------------------------------------------------------------------------------


class MotionExtractor:
    """Mean RAFT optical-flow magnitude between consecutive 8 FPS frames, then log."""

    fps = C.MOTION_SOURCE_FPS

    def __init__(self, device: str = "auto", batch_size: int = 16, chunk_seconds: float = 64.0) -> None:
        from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

        self.device = resolve_device(device)
        weights = Raft_Small_Weights.C_T_V2
        self.model = raft_small(weights=weights, progress=False).eval().to(self.device)
        self.transforms = weights.transforms()
        self.batch_size = batch_size
        self.chunk_seconds = chunk_seconds

    @torch.no_grad()
    def _pair_speeds(self, frames: np.ndarray) -> np.ndarray:
        tensor = torch.from_numpy(frames).permute(0, 3, 1, 2)  # uint8 [N, 3, H, W]
        speeds = []
        for i in range(0, tensor.shape[0] - 1, self.batch_size):
            a = tensor[i : i + self.batch_size]
            b = tensor[i + 1 : i + 1 + self.batch_size]
            a = a[: b.shape[0]]
            a, b = self.transforms(a, b)
            flow = self.model(a.to(self.device), b.to(self.device))[-1]
            speeds.append(flow.norm(dim=1).mean(dim=(1, 2)).float().cpu())
        return torch.cat(speeds).numpy() if speeds else np.zeros(0, dtype=np.float32)

    def extract(self, video: Path) -> Tuple[np.ndarray, Dict[str, object]]:
        from .tracks import log_mean_speed

        info = probe(video)
        frames_total = int(math.floor(info.duration_s * self.fps))
        step = int(self.chunk_seconds * self.fps)
        speeds = []
        for first in range(0, frames_total, step):
            count = min(step, frames_total - first) + 1  # one-frame overlap keeps pairs contiguous
            frames = decode_frames(video, start_s=first / self.fps, duration_s=count / self.fps, fps=self.fps,
                                   size=MOTION_SIZE, max_frames=count)
            speeds.append(self._pair_speeds(frames))
        mean_speed = np.concatenate(speeds) if speeds else np.zeros(0)
        if mean_speed.size < 2:
            raise MediaError(f"{video}: too few frames for motion")
        log_speed = log_mean_speed(mean_speed).astype(np.float32)
        meta = {
            "extractor": "torchvision raft_small C_T_V2", "fps": self.fps, "size": list(MOTION_SIZE),
            "first_sample_time_s": 0.5 / self.fps, "time_convention": "midpoint of frame pair k, k+1",
            "transform": "log(mean ||flow|| + 1e-3)", "units": "pixels per 1/8 s at 256x144",
            "duration_s": info.duration_s,
        }
        return log_speed, meta


def motion_sample_times(num_samples: int, meta: Dict[str, object]) -> np.ndarray:
    return float(meta["first_sample_time_s"]) + np.arange(num_samples) / float(meta["fps"])


# --------------------------------------------------------------------------------------
# Speech removal (Demucs) and target audio
# --------------------------------------------------------------------------------------


def separate_no_vocals(wav_in: Path, wav_out: Path, *, model: str = "htdemucs", device: str = "cpu") -> Path:
    """Run Demucs two-stem separation and keep ``no_vocals`` (MODEL_TRAINING.md §3 step 5)."""
    with tempfile.TemporaryDirectory(prefix="vid2vibe_demucs_") as tmp:
        cmd = [sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", model, "-d", device, "-o", tmp, str(wav_in)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise MediaError(f"demucs failed for {wav_in}: {proc.stderr.strip()[-400:]}")
        produced = Path(tmp) / model / Path(wav_in).stem / "no_vocals.wav"
        if not produced.is_file():
            raise MediaError(f"demucs did not produce {produced}")
        wav_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(produced), wav_out)
    return wav_out


def normalize_loudness(audio: np.ndarray, sample_rate: int, *, target_lufs: float = TARGET_LUFS,
                       peak_limit: float = PEAK_LIMIT) -> Tuple[np.ndarray, Dict[str, float]]:
    """Integrated-loudness normalization (ITU-R BS.1770 via pyloudnorm) with a peak ceiling."""
    import pyloudnorm

    meter = pyloudnorm.Meter(sample_rate)
    loudness = float(meter.integrated_loudness(audio.T.astype(np.float64)))
    gain_db = 0.0 if not math.isfinite(loudness) else target_lufs - loudness  # silence stays silent
    out = audio * (10 ** (gain_db / 20))
    peak = float(np.abs(out).max()) if out.size else 0.0
    if peak > peak_limit:
        out = out * (peak_limit / peak)
        gain_db += 20 * math.log10(peak_limit / peak)
    return out.astype(np.float32), {"input_lufs": loudness, "gain_db": gain_db, "target_lufs": target_lufs,
                                    "peak_limit": peak_limit}


def load_target_crop(stem_wav: Path, crop: C.CropWindow) -> Tuple[np.ndarray, Dict[str, float]]:
    """The VAE target: 1,320,960 samples (645 latent frames) of the stem, loudness-normalized."""
    audio = decode_audio(stem_wav, sample_rate=C.SAMPLE_RATE_HZ, channels=C.AUDIO_CHANNELS,
                         start_s=crop.start_s, duration_s=C.LATENT_GRID_SAMPLES / C.SAMPLE_RATE_HZ + 0.01)
    if audio.shape[1] < C.LATENT_GRID_SAMPLES - 64:
        raise MediaError(f"{stem_wav}: only {audio.shape[1]} samples from {crop.start_s}s")
    if audio.shape[1] < C.LATENT_GRID_SAMPLES:
        audio = np.pad(audio, ((0, 0), (0, C.LATENT_GRID_SAMPLES - audio.shape[1])))
    return normalize_loudness(audio[:, : C.LATENT_GRID_SAMPLES], C.SAMPLE_RATE_HZ)


@torch.no_grad()
def encode_latent(vae, audio: np.ndarray, device: torch.device) -> torch.Tensor:
    """Encode ``[2, 1320960]`` audio with the frozen VAE into a ``[64, 645]`` latent (float16 on disk)."""
    z = vae.encode(torch.from_numpy(audio)[None].to(device))
    return z[0].to(torch.float16).cpu()
