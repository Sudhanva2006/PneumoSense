"""Pretrained VGGish embedding extraction and feature reuse."""

from __future__ import annotations

from pathlib import Path
import json


VGGISH_FEATURE_COUNT = 128
VGGISH_REPOSITORY = "harritaylor/torchvggish"
VGGISH_SOURCE = "torchvggish port of TensorFlow VGGish weights"


def extract_vggish_embedding(samples, sample_rate: int, checkpoint_dir: str | Path):
    """Return a 128-dimensional embedding using pretrained torchvggish weights."""
    try:
        import numpy as np
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required for VGGish extraction. Install torch and retry."
        ) from exc

    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    marker = checkpoint_dir / "checkpoint_info.json"

    try:
        model = torch.hub.load(
            VGGISH_REPOSITORY,
            "vggish",
            pretrained=True,
            trust_repo=True,
        )
    except Exception as exc:
        raise RuntimeError(
            "Could not load the pretrained torchvggish checkpoint. "
            "Internet access is required for the first download."
        ) from exc

    model.eval()
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim != 1 or audio.size == 0:
        raise ValueError("VGGish extraction requires a non-empty mono signal")
    minimum_examples_samples = 16000
    if audio.size < minimum_examples_samples:
        pad_width = minimum_examples_samples - audio.size
        audio = np.pad(audio, (0, pad_width), mode="reflect")
    with torch.inference_mode():
        embedding = model(audio, fs=sample_rate)

    embedding_array = embedding.detach().cpu().numpy()
    if embedding_array.ndim == 1:
        embedding_array = embedding_array.reshape(1, -1)
    embedding_array = np.mean(embedding_array, axis=0, dtype=np.float32)
    embedding_array = embedding_array.astype(np.float32).reshape(-1)
    if embedding_array.size != VGGISH_FEATURE_COUNT:
        raise ValueError(
            f"VGGish dimension mismatch: expected {VGGISH_FEATURE_COUNT}, "
            f"got {embedding_array.size}"
        )

    marker.write_text(
        json.dumps(
            {
                "source": VGGISH_SOURCE,
                "repository": VGGISH_REPOSITORY,
                "embedding_dimensions": VGGISH_FEATURE_COUNT,
                "sample_rate_hz": 16000,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return embedding_array


def combine_features(feature_configuration: str, vggish, handcrafted) -> object:
    """Combine the selected feature configuration and validate dimensions."""
    import numpy as np

    vggish_array = np.asarray(vggish, dtype=np.float32).reshape(-1)
    handcrafted_array = np.asarray(handcrafted, dtype=np.float32).reshape(-1)

    if vggish_array.size != VGGISH_FEATURE_COUNT:
        raise ValueError(f"VGGish features must contain {VGGISH_FEATURE_COUNT} values")
    from .handcrafted_features import (
        HANDCRAFTED_FEATURE_COUNT,
    )
    if handcrafted_array.size != HANDCRAFTED_FEATURE_COUNT:
        raise ValueError(
            f"Handcrafted features must contain {HANDCRAFTED_FEATURE_COUNT} values"
        )

    if feature_configuration == "vggish":
        result = vggish_array
    elif feature_configuration == "handcrafted":
        result = handcrafted_array
    elif feature_configuration == "combined":
        result = np.concatenate([handcrafted_array, vggish_array])
    else:
        raise ValueError(f"Unknown feature configuration: {feature_configuration}")

    expected = {
        "vggish": 128,
        "handcrafted": 108,
        "combined": 236,
    }[feature_configuration]
    if result.size != expected:
        raise ValueError(
            f"Feature dimension mismatch for {feature_configuration}: "
            f"expected {expected}, got {result.size}"
        )
    return result