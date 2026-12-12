from argparse import Namespace
import json

import numpy as np
import pandas as pd
import pytest
import torch

from shifted_attention.config import ModelConfig
from shifted_attention.evaluation import tsad
from shifted_attention.evaluation.softplus import SixScaleSoftplus, release_checkpoint
from shifted_attention.model import SRSA


@torch.inference_mode()
def independent_view(model, observations, factor, width, stride):
    """Literal block/clock construction, followed by the full two-head forward."""
    blocks, centers = [], []
    for start in range(0, len(observations), factor):
        stop = min(len(observations), start + factor)
        block = observations[start:stop]
        columns = [v[np.isfinite(v)] for v in block.T]
        blocks.append([np.mean(v, dtype=np.float64) if len(v) else np.nan for v in columns])
        centers.append((start + stop - 1) / 2)
    signal = np.asarray(blocks, dtype=np.float32)
    k = min(width, len(signal))
    starts = set(range(0, len(signal) - k + 1, stride)) | {len(signal) - k}
    total = np.zeros(len(signal))
    hits = np.zeros(len(signal), dtype=int)
    for start in sorted(starts):
        data = signal[start:start + k]
        valid = np.isfinite(data)
        cleaned = np.zeros_like(data)
        for j, col in enumerate(data.T):
            observed = valid[:, j]
            if observed.any():
                low, med, high = np.quantile(col[observed], [.25, .5, .75])
                spread = high - low
                scale = np.float32(max(1e-3, spread / 1.349) if spread >= 1e-3 else 1.)
                cleaned[observed, j] = np.clip((col[observed] - np.float32(med)) / scale, -30, 30)
        result = model(torch.from_numpy(cleaned[None]), torch.from_numpy(valid[None]),
                       torch.arange(k, dtype=torch.float64)[None],
                       torch.ones(1, data.shape[1], dtype=torch.bool))
        ok = result["anomaly_valid"][0].numpy()
        total[start:start+k] += np.where(ok, result["anomaly_logits"][0].numpy(), 0)
        hits[start:start+k] += ok
    means = np.divide(total, hits, where=hits > 0, out=np.zeros_like(total))
    return np.interp(np.arange(len(observations)), centers, means), hits


def test_six_scale_score_matches_literal_two_head_reconstruction():
    torch.manual_seed(19)
    model = SRSA(ModelConfig.fixture()).eval()
    x = np.random.default_rng(12).normal(size=(45, 4)).astype("float32")
    x[:, 2] = 3.
    x[7] = np.nan
    x[29:38, 0] = np.inf
    x[:20, 3] = np.nan
    detector = SixScaleSoftplus(model, window_size=15, step_size=7)
    score, count = detector.score_with_coverage(x)
    views = [independent_view(model, x, scale, 15, 7) for scale in (1, 2, 4, 8, 16, 32)]
    expectation = np.mean([np.logaddexp(0., aligned) for aligned, _ in views], axis=0)
    np.testing.assert_array_equal(count, views[0][1])
    np.testing.assert_allclose(score, np.where(count > 0, expectation, 0.), rtol=0, atol=1e-7)
    assert np.isfinite(score).all() and score[7] == 0
    assert np.any(np.abs(expectation - np.logaddexp(0., np.mean([v for v, _ in views], axis=0))) > .0001)


def test_public_release_rejects_another_file(tmp_path):
    path = tmp_path/"weights.pt"
    path.write_bytes(b"incorrect release")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        release_checkpoint(path)


def test_default_tsb_srsa_uses_only_the_observations_and_caches_its_protocol(tmp_path, monkeypatch):
    series = tmp_path/"001_MSL_id_4_Sensor_tr_900_1st_2.csv"
    data = pd.DataFrame({"x":[1.11, 7., 3., 4.42], "y":[2., 6., 8., 5.], "Label":[0, 0, 1, 0]})
    data.to_csv(series, index=False)
    calls = []

    class Model:
        class config:
            architecture_id = "dual-stream-srsa-v1"
            system = "F"

    class Frozen:
        model = Model()
        bf16 = False

        def score_with_coverage(self, x):
            np.testing.assert_array_equal(x, data.iloc[:, :2].to_numpy(dtype="float32"))
            calls.append("scores")
            return np.arange(4, dtype=float), np.ones(4, dtype=int)

    def pretrained(checkpoint, *, device, window_size, step_size):
        assert checkpoint is None and device == "cpu" and (window_size, step_size) == (2048, 512)
        return Frozen()

    monkeypatch.setattr(SixScaleSoftplus, "from_pretrained", staticmethod(pretrained))
    monkeypatch.setattr(tsad, "inventory", lambda base, split, paper: [series])
    monkeypatch.setattr(tsad, "backend", lambda *args: (
        lambda x, rank: 3, lambda y, s, w: dict.fromkeys(tsad.TSB_METRICS, .5)))
    args = Namespace(action="tsb", predictor="srsa", split="M", checkpoint=None, device="cpu",
                     width=None, stride=None, output=tmp_path/"out", data=tmp_path)
    tsad.run(args)
    tsad.run(args)
    record = json.loads((args.output/"M"/(series.stem+".json")).read_bytes())
    assert calls == ["scores"]
    assert record["identity"]["readout"] == "six-scale-softplus"
    assert record["reference_positive_rows"] is None and record["start_row_retained"] == 0
