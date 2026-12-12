"""Six-scale retrospective anomaly detection on an observation matrix [time, channel]."""
import os
from pathlib import Path

import numpy as np
import torch

from ..config import ModelConfig
from ..model import SRSA
from .assets import digest, download
from .inference import normalizer, starts

RESOLUTIONS = (1, 2, 4, 8, 16, 32)
WEIGHTS_SHA256 = "7349e86b9149233ec79e866035c85e32c636153a00181fe5634f934fb174f7aa"
WEIGHTS_URL = (
    "https://huggingface.co/ayumurephael/SRSA-256-step16000/resolve/"
    "ae5837d89e66a0e1d1acc34e2209f7302ab606cf/srsa-256-step16000.pt"
)


def release_checkpoint(path=None):
    """Resolve and verify the public 16k weight file before loading it."""
    local = path if path is not None else os.environ.get("TSB_AD_SRSA_WEIGHTS")
    if local is None:
        cache = Path(torch.hub.get_dir()) / "checkpoints"
        return download(WEIGHTS_URL, cache / f"srsa-256-step16000-{WEIGHTS_SHA256[:12]}.pt",
                        WEIGHTS_SHA256)
    path = Path(local).expanduser()
    if digest(path) != WEIGHTS_SHA256:
        raise ValueError(f"SRSA step-16000 checkpoint SHA-256 mismatch: {path}")
    return path


def _block_view(values, resolution):
    begin = np.arange(0, len(values), resolution)
    end = np.minimum(begin + resolution, len(values))
    centers = (begin + end - 1) / 2
    if resolution == 1:
        return values, centers
    finite = np.isfinite(values)
    sums = np.add.reduceat(np.where(finite, values, 0), begin, axis=0, dtype=np.float64)
    counts = np.add.reduceat(finite, begin, axis=0, dtype=np.int64)
    pooled = np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)
    return pooled.astype(np.float32), centers


def _window(window):
    observed = np.isfinite(window)
    if observed.all():
        low, median, high = np.quantile(window, [.25, .5, .75], axis=0)
        spread = high - low
        center = median.astype(np.float32)
        scale = np.where(spread >= 1e-3, np.maximum(1e-3, spread / 1.349), 1.).astype(np.float32)
    else:
        center, scale = normalizer(window)
    filled = np.where(observed, window, center)
    return np.clip((filled - center) / scale, -30, 30), observed


class _AnomalyNetwork(SRSA):
    """Only the shared backbone and point head are retained in the deployment model."""

    def __init__(self, config):
        super().__init__(config)
        self.remove_reconstruction_head()
        for name in ("root_pool", "root_compress", "root_norm", "root_self", "root_score"):
            delattr(self, name)

    forward = SRSA.anomaly_window


class SixScaleSoftplus:
    """Average Softplus scores after mapping each resolution's logits to the original clock."""

    def __init__(self, model, *, window_size=2048, step_size=512):
        if (type(window_size) is not int or type(step_size) is not int
                or not 0 < step_size <= window_size):
            raise ValueError("Expected integer 0 < step_size <= window_size")
        if model.training:
            raise ValueError("Call model.eval() before constructing the anomaly detector")
        self.model = model
        self.device = next(model.parameters()).device
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("SRSA supports CPU and CUDA inference")
        self.bf16 = self.device.type == "cuda" and torch.cuda.get_device_capability(self.device)[0] >= 8
        self.window_size = window_size
        self.step_size = step_size

    @classmethod
    def from_pretrained(cls, checkpoint_path=None, *, device=None, window_size=2048, step_size=512):
        """Load the hash-verified public release, retaining only the anomaly network."""
        path = release_checkpoint(checkpoint_path)
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        release = torch.load(path, map_location="cpu", weights_only=True)
        config = ModelConfig.from_checkpoint(release["model_config"])
        model = _AnomalyNetwork(config)
        detection = {k:v for k,v in release["model"].items()
                     if k != "mask_embedding" and not k.startswith(("root_", "reconstructor."))}
        model.load_state_dict(detection, strict=True)
        model.to(device).eval().requires_grad_(False)
        return cls(model, window_size=window_size, step_size=step_size)

    def _predict_batch(self, windows):
        values, masks = zip(*windows)
        x = torch.from_numpy(np.ascontiguousarray(np.stack(values))).to(self.device)
        observed = torch.from_numpy(np.ascontiguousarray(np.stack(masks))).to(self.device)
        batch, length, channels = x.shape
        clock = torch.arange(length, dtype=torch.float64, device=self.device).expand(batch, -1)
        active = torch.ones(batch, channels, dtype=torch.bool, device=self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16, cache_enabled=False):
            logits, valid = self.model.anomaly_window(x, observed, clock, active)
        logits = logits.float().cpu().numpy()
        valid = valid.cpu().numpy()
        if not np.isfinite(logits[valid]).all():
            raise ValueError("SRSA produced a nonfinite anomaly logit")
        return logits, valid

    def _view_logits(self, view):
        length = min(self.window_size, len(view))
        positions = starts(len(view), self.window_size, self.step_size)
        total = np.zeros(len(view), dtype=np.float64)
        counts = np.zeros(len(view), dtype=np.int32)
        batch = min(12, max(1, 88 // view.shape[1]), len(positions)) if self.bf16 else 1
        index = 0
        while index < len(positions):
            current = positions[index:index + batch]
            windows = [_window(view[t:t + length]) for t in current]
            windows.extend([windows[-1]] * (batch - len(current)))
            try:
                logits, valid = self._predict_batch(windows)
                if index == 0 and batch > 1:
                    single, _ = self._predict_batch(windows[:1])
                    if np.max(np.abs(single[0] - logits[0])) > 1e-6:
                        batch = max(1, batch // 2)
                        continue
            except torch.cuda.OutOfMemoryError:
                if batch == 1:
                    raise
                batch = max(1, batch // 2)
                continue
            for start, z, ok in zip(current, logits, valid):
                total[start:start + length] += np.where(ok, z, 0)
                counts[start:start + length] += ok
            index += len(current)
        return np.divide(total, counts, out=np.zeros_like(total), where=counts > 0), counts

    @torch.inference_mode()
    def score_with_coverage(self, observations):
        """Return one score and the number of valid native-resolution windows per timestamp."""
        x = np.asarray(observations, dtype=np.float32)
        if x.ndim == 1:
            x = x[:, None]
        if x.ndim != 2 or min(x.shape) < 1:
            raise ValueError("Expected a nonempty [time, channels] observation matrix")
        total = np.zeros(len(x), dtype=np.float64)
        clock = np.arange(len(x))
        for resolution in RESOLUTIONS:
            view, centers = _block_view(x, resolution)
            logits, counts = self._view_logits(view)
            if resolution == 1:
                native_counts = counts
            total += np.logaddexp(0., np.interp(clock, centers, logits))
        return np.where(native_counts > 0, total / len(RESOLUTIONS), 0.), native_counts

    def decision_function(self, observations):
        """Return float64 anomaly scores in original row order. Higher is more anomalous."""
        return self.score_with_coverage(observations)[0]
