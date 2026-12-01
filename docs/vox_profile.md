# Vox-Profile

[Vox-Profile](https://github.com/tiantiaf0627/vox-profile-release) estimates
speaker and speech traits from English speech without a reference recording or
transcript. VERSA supports the seven
[released WavLM heads](https://huggingface.co/collections/tiantiaf/vox-profile).
The upstream source and model cards specify their license and use terms.
Follow the terms for each selected checkpoint. Predictions are model estimates
and can be unreliable outside the training conditions.

## Installation and scoring

Use a separate VERSA environment if other backends need a different Transformers
version. The installer checks out the pinned Vox-Profile source and installs the
optional inference dependencies. Set `PYTHON` if the VERSA environment uses a
different interpreter.

```bash
bash tools/install_vox_profile.sh
versa-score \
  --score_config egs/separate_metrics/vox_profile.yaml \
  --pred generated.scp \
  --output_file vox_profile.jsonl \
  --io soundfile
```

Add `--use_gpu` for CUDA. The default recipe selects categorical emotion.
Uncomment other profiles as needed. Each selected profile loads a separate
WavLM-large model, and the first run downloads the selected Hugging Face
checkpoints and their WavLM backbone. Set `HF_HUB_CACHE` before starting the
scorer to share downloads. For a source checkout outside
`versa_cache/vox-profile-release`, pass its path as the install script's first
argument and set `model_dir` in the score config.

Supply mono speech. VERSA resamples to 16 kHz, abstains below three seconds,
and uses the first 15 seconds of longer clips. The speech-flow head averages
probabilities across complete three-second windows spaced one second apart.

| Profile | JSONL fields |
| --- | --- |
| `categorical_emotion` | `vox_profile_emotion_<label>`, nine class probabilities |
| `dimensional_emotion` | `vox_profile_emotion_{arousal,valence,dominance}`, native regression values |
| `speech_flow` | `vox_profile_speech_flow_{fluent,disfluent}` and five `vox_profile_disfluency_<type>` probabilities |
| `voice_quality` | `vox_profile_voice_quality_<label>`, 25 independent probabilities |
| `broad_accent` | `vox_profile_broad_accent_<label>`, three class probabilities |
| `narrow_accent` | `vox_profile_narrow_accent_<label>`, 16 class probabilities |
| `age_sex` | `vox_profile_age_years` and the checkpoint's `vox_profile_sex_{female,male}` probabilities |

VERSA reports numeric summaries for these fields and excludes them from quality
rankings. To run the opt-in checkpoint smoke tests after installation, run
`VERSA_RUN_REAL_MODEL_TESTS=1 python -m pytest -c ci/pytest-core.ini --rootdir=. -m real_model test/test_metrics/test_vox_profile.py`.
