"""Audio–text embeddings of recordings with CLAP, for search by sound and by words.

CLAP (Contrastive Language–Audio Pretraining) places a clip of audio and a sentence in the same
512-dimensional space, so that "solo piano, slow and quiet" lies near recordings that sound like
that. `ClapEmbedder` wraps LAION's ``laion/larger_clap_general``, open weights under the
Apache 2.0 licence, trained on general audio, music and speech. LAION's music-only model,
``laion/larger_clap_music``, is not the default: its Hugging Face copy scores every clip against
every text near zero, with transformers 4 and 5 alike, and its logit scale is that of an untrained
model. On 100 ten-second clips of ten genre tags, ``larger_clap_general`` named the tag from the
audio alone for 51 of them and the smaller ``laion/clap-htsat-unfused`` for 32, against 10 by
chance. `embed_recording` describes a whole recording by the mean of a few
10-second windows spread across it, since the model sees 10 s at a time; the windows are placed
at fixed fractions of the duration, so the result is the same on every run.

The vectors are unit length, so the dot product of two is their cosine similarity.
`musiscape.collection.add_embeddings` puts them in a collection database, and the MCP server's
``similar`` tool searches them by text or by another recording.

Requires the ``embed`` extra (``pip install musiscape[embed]``): torch and transformers. A GPU
is used when torch sees one.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

MODEL = "laion/larger_clap_general"
#: A trained CLAP model has a logit scale well above this; an untrained or broken copy sits near 1.
MIN_LOGIT_SCALE = 5.0
SR = 48000
WINDOW_S = 10.0


class ClapEmbedder:
    """A CLAP model ready to embed audio clips and texts.

    Args:
        model: a Hugging Face model id or local folder of a CLAP model.
        device: ``"cuda"``, ``"cpu"`` or None for the GPU when there is one.
    """

    def __init__(self, model: str = MODEL, device: str | None = None):
        try:
            import torch
            from transformers import ClapModel, ClapProcessor
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError("musiscape.embed needs the embed extra: "
                              "pip install 'musiscape[embed]'") from e
        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model
        self.model = ClapModel.from_pretrained(model).to(self.device).eval()
        self.processor = ClapProcessor.from_pretrained(model)
        self.sr = self.processor.feature_extractor.sampling_rate
        scale = float(self.model.logit_scale_a.detach().exp())
        if scale < MIN_LOGIT_SCALE:
            raise ValueError(f"{model} has a logit scale of {scale:.2f}, the value of an untrained "
                             f"model; its audio and text vectors would not match. Use another "
                             f"CLAP model, such as {MODEL}")

    def _unit(self, x) -> np.ndarray:
        if not isinstance(x, self._torch.Tensor):  # transformers 5 returns an output object
            x = x.pooler_output
        x = x.detach().float().cpu().numpy()
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)

    def audio(self, clips: list[np.ndarray], batch: int = 16) -> np.ndarray:
        """Unit vectors of mono clips at `self.sr`, each up to 10 s; shape (n, 512)."""
        out = []
        for i in range(0, len(clips), batch):
            inputs = self.processor(audio=[np.asarray(c, dtype=np.float32)
                                           for c in clips[i:i + batch]],
                                    sampling_rate=self.sr, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with self._torch.no_grad():
                out.append(self._unit(self.model.get_audio_features(**inputs)))
        return np.concatenate(out) if out else np.zeros((0, 512), np.float32)

    def text(self, texts: list[str] | str) -> np.ndarray:
        """Unit vectors of texts; shape (n, 512)."""
        texts = [texts] if isinstance(texts, str) else list(texts)
        inputs = self.processor(text=texts, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self._torch.no_grad():
            return self._unit(self.model.get_text_features(**inputs))


def window_starts(duration_s: float, n: int = 3, window_s: float = WINDOW_S) -> list[float]:
    """Start times of ``n`` windows centred at 1/(n+1), 2/(n+1), ... of the duration.

    A recording shorter than ``n`` windows gets fewer, and one shorter than a window gets one
    window from the start."""
    if duration_s <= window_s:
        return [0.0]
    n = max(1, min(n, int(duration_s // window_s)))
    return [min(max(0.0, duration_s * (i + 1) / (n + 1) - window_s / 2), duration_s - window_s)
            for i in range(n)]


def recording_windows(path: str | Path, duration_s: float, n: int = 3,
                      window_s: float = WINDOW_S, sr: int = SR) -> list[np.ndarray]:
    """The windows of `window_starts`, decoded by ffmpeg to mono at ``sr``."""
    from .io import _ffmpeg_mono
    return [_ffmpeg_mono(Path(path), sr, offset=t, duration=window_s)
            for t in window_starts(duration_s, n, window_s)]


def mean_unit(vectors: np.ndarray) -> np.ndarray:
    """The mean of unit vectors, scaled back to unit length."""
    m = np.asarray(vectors, dtype=np.float32).mean(axis=0)
    return m / max(float(np.linalg.norm(m)), 1e-12)


def embed_recording(embedder: ClapEmbedder, path: str | Path, duration_s: float, n: int = 3,
                    window_s: float = WINDOW_S) -> np.ndarray:
    """One unit vector for a whole recording: the mean of ``n`` windows across it."""
    clips = recording_windows(path, duration_s, n, window_s, embedder.sr)
    return mean_unit(embedder.audio([c for c in clips if len(c)]))
