"""Check Vox-Profile inference contracts and its optional scorer integration."""

import json
import os
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import soundfile as sf
import torch
import yaml

from versa.completion import metric_entry
from versa.reporting import metric_category, metric_direction, summarize_metric
from versa.scorer_shared import VersaScorer
from versa.utterance_metrics import vox_profile


@pytest.mark.parametrize(
    "profile,output,key,expected,count",
    [
        (
            "age_sex",
            (torch.tensor([[0.4]]), torch.zeros(1, 2)),
            "vox_profile_age_years",
            40,
            3,
        ),
        (
            "broad_accent",
            (torch.zeros(1, 3), torch.ones(1, 5)),
            "vox_profile_broad_accent_british_isles",
            1 / 3,
            3,
        ),
        (
            "narrow_accent",
            torch.zeros(1, 16),
            "vox_profile_narrow_accent_welsh",
            1 / 16,
            16,
        ),
        (
            "voice_quality",
            torch.zeros(1, 25),
            "vox_profile_voice_quality_shrill",
            0.5,
            25,
        ),
        (
            "categorical_emotion",
            (torch.zeros(1, 9),),
            "vox_profile_emotion_neutral",
            1 / 9,
            9,
        ),
        (
            "dimensional_emotion",
            (torch.full((1, 1), 0.3),) * 3,
            "vox_profile_emotion_valence",
            0.3,
            3,
        ),
    ],
)
def test_decodes_released_head_outputs(profile, output, key, expected, count):
    scores = vox_profile._compute_profile(
        profile, lambda audio: output, torch.zeros(1, 48000)
    )
    assert len(scores) == count
    assert scores[key] == pytest.approx(expected)


def test_speech_flow_uses_overlapping_windows_and_averages_probabilities():
    def predict(windows):
        assert windows.shape == (3, 48000)
        assert windows[:, 0].tolist() == [0, 16000, 32000]
        flow = torch.tensor([[0.0, 0.0], [0.0, 0.0], [0.0, 2.0]])
        return flow, torch.zeros(3, 5)

    scores = vox_profile._compute_profile(
        "speech_flow", predict, torch.arange(80000)[None, :]
    )
    assert scores["vox_profile_speech_flow_fluent"] == pytest.approx(
        (1 + 1 / (1 + np.exp(2))) / 3
    )
    assert scores["vox_profile_disfluency_block"] == 0.5


def test_wrapper_uses_checkout_helpers_without_overwriting_other_imports(
    tmp_path, monkeypatch
):
    upstream = tmp_path / "src" / "model"
    module = upstream / "emotion" / "wavlm.py"
    module.parent.mkdir(parents=True)
    (upstream / "adapter.py").write_text("VALUE = 'upstream'\n", encoding="utf-8")
    module.write_text(
        "import sys\nfrom pathlib import Path\n"
        "sys.path.append(str(Path(__file__).parents[1]))\n"
        "from adapter import VALUE\n"
        "class WavLMWrapper:\n    origin = VALUE\n",
        encoding="utf-8",
    )
    other_adapter = ModuleType("adapter")
    monkeypatch.setitem(sys.modules, "adapter", other_adapter)
    path_before = list(sys.path)

    wrapper = vox_profile._load_wrapper(module)
    assert wrapper.origin == "upstream"
    assert sys.modules["adapter"] is other_adapter
    assert sys.path == path_before


def test_scorer_loads_recipe_and_writes_scores_and_abstentions(tmp_path, monkeypatch):
    loaded = []

    def load(model_dir, profile, device):
        loaded.append((profile, device))

        def predict(audio):
            assert audio.shape == (1, 240000)
            assert audio.dtype == torch.float32
            assert not torch.is_grad_enabled()
            return (torch.zeros(1, 9),)

        return predict

    monkeypatch.setattr(vox_profile, "_load_model", load)
    recipe = Path("egs/separate_metrics/vox_profile.yaml")
    config = yaml.safe_load(recipe.read_text(encoding="utf-8"))
    scorer = VersaScorer()
    assert scorer.registry.get_metadata("vox_profile").auto_install is False
    suite = scorer.load_metrics(config, use_gt=False, use_gpu=False)
    assert loaded == [("categorical_emotion", "cpu")]

    paths = {}
    for name, samples in (("long", 17 * 8000), ("short", 2 * 8000)):
        path = tmp_path / f"{name}.wav"
        time = np.arange(samples) / 8000
        sf.write(path, 0.1 * np.sin(2 * np.pi * 160 * time), 8000)
        paths[name] = str(path)
    output = tmp_path / "scores.jsonl"
    scorer.score_utterances(paths, suite, output_file=str(output), io="soundfile")
    rows = [json.loads(line) for line in output.read_text().splitlines()]

    assert rows[0]["vox_profile_emotion_neutral"] == pytest.approx(1 / 9)
    assert metric_entry(rows[0], "vox_profile")["status"] == "success"
    assert rows[1]["vox_profile"] is None
    assert metric_entry(rows[1], "vox_profile")["status"] == "abstained"


def test_voice_quality_is_a_descriptive_profile_in_reports():
    key = "test_vox_profile_voice_quality_deep"
    assert metric_category(key) == "audio_features"
    assert metric_direction(key) is None
    summary = summarize_metric(key, [{"key": "test", key: 0.5}])
    assert summary.mean == 0.5
    assert summary.best_key == summary.worst_key == ""


@pytest.mark.real_model
@pytest.mark.parametrize("profile", vox_profile.PROFILES)
def test_released_checkpoint_smoke(profile):
    if os.environ.get("VERSA_RUN_REAL_MODEL_TESTS") != "1":
        pytest.skip(
            "Set VERSA_RUN_REAL_MODEL_TESTS=1 to run real Vox-Profile inference"
        )

    metric = vox_profile.VoxProfileMetric({"profiles": [profile]})
    time = np.arange(48000) / 16000
    waveform = (0.1 * np.sin(2 * np.pi * 160 * time)).astype(np.float32)
    scores = metric.compute(waveform)
    assert scores and np.isfinite(list(scores.values())).all()
