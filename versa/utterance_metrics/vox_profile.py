"""Optional Vox-Profile WavLM inference for speaker and speech traits."""

import hashlib
import importlib.util
import sys
from functools import lru_cache, partial
from numbers import Integral
from pathlib import Path
from threading import Lock

from versa.definition import BaseMetric, MetricCategory, MetricMetadata, MetricType


SAMPLE_RATE = 16000
MIN_SECONDS = 3
MAX_SECONDS = 15
DEFAULT_PROFILE = "categorical_emotion"
DEFAULT_MODEL_DIR = "versa_cache/vox-profile-release"

# The released checkpoints use different wrappers and output heads.
PROFILES = {
    "age_sex": ("age_sex/wavlm_demographics.py", "wavlm-large-age-sex"),
    "broad_accent": ("accent/wavlm_accent.py", "wavlm-large-broader-accent"),
    "narrow_accent": ("accent/wavlm_accent.py", "wavlm-large-narrow-accent"),
    "voice_quality": (
        "voice_quality/wavlm_voice_quality.py",
        "wavlm-large-voice-quality",
    ),
    "speech_flow": ("fluency/wavlm_fluency.py", "wavlm-large-speech-flow"),
    "categorical_emotion": (
        "emotion/wavlm_emotion.py",
        "wavlm-large-categorical-emotion",
    ),
    "dimensional_emotion": (
        "emotion/wavlm_emotion_dim.py",
        "wavlm-large-msp-podcast-emotion-dim",
    ),
}
BROAD_ACCENTS = ("british_isles", "north_america", "other")
NARROW_ACCENTS = (
    "east_asia",
    "english",
    "germanic",
    "irish",
    "north_america",
    "northern_irish",
    "oceania",
    "other",
    "romance",
    "scottish",
    "semitic",
    "slavic",
    "south_african",
    "southeast_asia",
    "south_asia",
    "welsh",
)
VOICE_QUALITIES = (
    "shrill",
    "nasal",
    "deep",
    "silky",
    "husky",
    "raspy",
    "guttural",
    "vocal_fry",
    "booming",
    "authoritative",
    "loud",
    "hushed",
    "soft",
    "crisp",
    "slurred",
    "lisp",
    "stammering",
    "singsong",
    "pitchy",
    "flowing",
    "monotone",
    "staccato",
    "punctuated",
    "enunciated",
    "hesitant",
)
EMOTIONS = (
    "anger",
    "contempt",
    "disgust",
    "fear",
    "happiness",
    "neutral",
    "sadness",
    "surprise",
    "other",
)
DISFLUENCIES = (
    "block",
    "prolongation",
    "sound_repetition",
    "word_repetition",
    "interjection",
)
_BACKEND_IMPORT_LOCK = Lock()
_BACKEND_HELPERS = ("adapter", "revgrad", "revgrad_func")


@lru_cache(maxsize=None)
def _load_wrapper(module_path):
    """Import a wrapper from the upstream checkout and scope its bare imports."""
    if not module_path.is_file():
        raise FileNotFoundError(
            f"Missing Vox-Profile source file {module_path}. "
            "Run tools/install_vox_profile.sh or set model_dir."
        )
    digest = hashlib.sha256(str(module_path).encode()).hexdigest()[:12]
    name = f"_versa_vox_profile_{digest}"
    spec = importlib.util.spec_from_file_location(name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import Vox-Profile source file {module_path}")

    with _BACKEND_IMPORT_LOCK:
        original_path = sys.path[:]
        # Upstream imports helpers with generic top-level names.
        original_helpers = {key: sys.modules.pop(key, None) for key in _BACKEND_HELPERS}
        sys.path.insert(0, str(module_path.parents[1]))
        try:
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        except ImportError as error:
            raise ImportError(
                f"Cannot load Vox-Profile backend: {error}. "
                "Install its dependencies with tools/install_vox_profile.sh."
            ) from error
        finally:
            sys.path[:] = original_path
            for key, original in original_helpers.items():
                sys.modules.pop(key, None)
                if original is not None:
                    sys.modules[key] = original
    return module.WavLMWrapper


def _extract_on_cpu(processor, waveform, **kwargs):
    """Keep the upstream NumPy feature extractor compatible with CUDA inference."""
    return processor(waveform.detach().cpu().numpy(), **kwargs)


def _load_model(model_dir, profile, device):
    """Load one official WavLM checkpoint using its released wrapper."""
    module, checkpoint = PROFILES[profile]
    wrapper = _load_wrapper(model_dir / "src" / "model" / module)
    model = wrapper.from_pretrained(f"tiantiaf/{checkpoint}").to(device).eval()
    model.processor = partial(_extract_on_cpu, model.processor)
    return model


def _prepare_waveform(predictions, sample_rate):
    """Prepare up to 15 seconds of mono float32 audio at 16 kHz."""
    import numpy as np

    from versa.audio_utils import resample_audio

    if isinstance(sample_rate, bool) or not isinstance(sample_rate, Integral):
        raise ValueError("Vox-Profile requires a positive integer sample rate")
    if sample_rate <= 0:
        raise ValueError("Vox-Profile requires a positive integer sample rate")
    audio = np.asarray(predictions)
    if audio.ndim == 2:
        # VERSA's decoded multichannel waveforms are samples by channels.
        audio = audio.mean(axis=1)
    if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
        raise ValueError("Vox-Profile requires nonempty, finite audio")
    if audio.size < MIN_SECONDS * sample_rate:
        return None
    # Preserve right-hand filter context past the crop when resampling.
    audio = audio[: (MAX_SECONDS + 1) * sample_rate].astype(np.float32, copy=False)
    return resample_audio(audio, sample_rate, SAMPLE_RATE)[: MAX_SECONDS * SAMPLE_RATE]


def _scores(prefix, labels, scores):
    """Map validated model outputs to flat, JSON-compatible score fields."""
    import torch

    if scores.shape != (len(labels),) or not torch.isfinite(scores).all():
        raise ValueError(f"Vox-Profile returned invalid {prefix} scores")
    return {
        f"vox_profile_{prefix}_{label}": value
        for label, value in zip(labels, scores.tolist())
    }


def _compute_profile(profile, model, audio):
    """Decode a released head with the model author's labels and activation."""
    import torch

    if profile == "speech_flow":
        # Upstream uses 3-second windows with a 1-second hop.
        windows = audio[0].unfold(0, MIN_SECONDS * SAMPLE_RATE, SAMPLE_RATE)
        flow, disfluency = model(windows.contiguous())
        return {
            **_scores("speech_flow", ("fluent", "disfluent"), flow.softmax(-1).mean(0)),
            **_scores("disfluency", DISFLUENCIES, disfluency.sigmoid().mean(0)),
        }

    outputs = model(audio)
    if profile == "age_sex":
        age, sex, *_ = outputs
        return {
            **_scores("age", ("years",), age[0] * 100),
            **_scores("sex", ("female", "male"), sex[0].softmax(-1)),
        }
    if profile == "dimensional_emotion":
        return _scores(
            "emotion",
            ("arousal", "valence", "dominance"),
            torch.cat(outputs[:3], dim=-1)[0],
        )
    if profile == "categorical_emotion":
        return _scores("emotion", EMOTIONS, outputs[0][0].softmax(-1))
    if profile == "voice_quality":
        return _scores("voice_quality", VOICE_QUALITIES, outputs[0].sigmoid())

    # Some accent wrapper configurations also return a dataset prediction.
    logits = outputs[0] if isinstance(outputs, tuple) else outputs
    labels = BROAD_ACCENTS if profile == "broad_accent" else NARROW_ACCENTS
    return _scores(profile, labels, logits[0].softmax(-1))


class VoxProfileMetric(BaseMetric):
    """Reference-free Vox-Profile speaker and speech trait estimates."""

    def _setup(self):
        """Load only the selected WavLM heads onto the requested device."""
        profiles = self.config.get("profiles", [DEFAULT_PROFILE])
        if (
            not isinstance(profiles, (list, tuple))
            or not profiles
            or any(
                not isinstance(name, str) or name not in PROFILES for name in profiles
            )
        ):
            raise ValueError(
                f"Vox-Profile profiles must be a nonempty list from {tuple(PROFILES)}"
            )
        if len(set(profiles)) != len(profiles):
            raise ValueError("Vox-Profile profiles cannot contain duplicates")
        model_dir = (
            Path(self.config.get("model_dir", DEFAULT_MODEL_DIR)).expanduser().resolve()
        )
        self.device = "cuda" if self.config.get("use_gpu", False) else "cpu"
        self.models = {
            profile: _load_model(model_dir, profile, self.device)
            for profile in profiles
        }

    def compute(self, predictions, references=None, metadata=None):
        """Score an utterance, abstaining when it is shorter than three seconds."""
        import torch

        audio = _prepare_waveform(
            predictions, (metadata or {}).get("sample_rate", SAMPLE_RATE)
        )
        if audio is None:
            return None

        audio = torch.as_tensor(audio, device=self.device).unsqueeze(0)
        results = {}
        with torch.inference_mode():
            for profile, model in self.models.items():
                results.update(_compute_profile(profile, model, audio))
        return results

    def get_metadata(self):
        """Return Vox-Profile metadata without loading model assets."""
        return _vox_profile_metadata()


def _vox_profile_metadata():
    """Describe the optional backend for metric discovery."""
    return MetricMetadata(
        name="vox_profile",
        category=MetricCategory.INDEPENDENT,
        metric_type=MetricType.DICT,
        requires_reference=False,
        requires_text=False,
        gpu_compatible=True,
        auto_install=False,
        dependencies=[
            "torch",
            "transformers",
            "huggingface_hub",
            "speechbrain",
            "loralib",
        ],
        description="Vox-Profile WavLM speaker and speech trait estimates",
        paper_reference="https://openreview.net/forum?id=qmGQoZfkEN",
        implementation_source="https://github.com/tiantiaf0627/vox-profile-release",
    )


def register_vox_profile_metric(registry):
    """Register Vox-Profile with the runtime metric registry."""
    registry.register(VoxProfileMetric, _vox_profile_metadata())
