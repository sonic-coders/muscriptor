"""Tests for model-architecture config resolution.

Covers ``_config_from_json`` (defensive JSON/encoding handling) and the
fallback chain of ``_resolve_config``: a corrupt, foreign or truncated
``config.json`` next to the weights must degrade to a warning plus the
built-in architecture table — never crash the model load with a raw
``UnicodeDecodeError`` (see https://github.com/sonic-coders/muscriptor
user report: ``'utf-8' codec can't decode byte 0xe0``).
"""

import json

import pytest

from muscriptor.transcription_model import (
    _CONFIGS,
    _ModelConfig,
    _config_from_json,
    _resolve_config,
)


def _write(path, payload):
    """Write ``payload`` (str or bytes) to ``path``."""
    data = payload.encode("utf-8") if isinstance(payload, str) else payload
    path.write_bytes(data)
    return path


def _valid_payload(**overrides):
    """A minimal valid config.json body for the 'medium' variant."""
    base = {
        "dim": 1024,
        "num_heads": 16,
        "num_layers": 24,
        "card": 1395,
        # Extra fields a real HuggingFace config.json might carry.
        "model_type": "muscriptor",
        "description": "MuScriptor transcription model",
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# _config_from_json
# ---------------------------------------------------------------------------


def test_reads_a_plain_utf8_config(tmp_path):
    path = _write(tmp_path / "config.json", json.dumps(_valid_payload()))
    cfg = _config_from_json(path)
    assert cfg == _ModelConfig(dim=1024, num_heads=16, num_layers=24, card=1395)


def test_reads_extra_fields_are_ignored(tmp_path):
    path = _write(tmp_path / "config.json", json.dumps(_valid_payload(unused=[1, 2])))
    assert _config_from_json(path).dim == 1024


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16", "cp1252", "latin-1"])
def test_reads_non_utf8_encodings(tmp_path, encoding):
    # A config.json saved with a non-UTF-8 codec (e.g. accented characters in
    # a description field) must still parse instead of crashing.
    payload = json.dumps(_valid_payload(description="café – naïve résumé"))
    path = _write(tmp_path / "config.json", payload.encode(encoding))
    assert _config_from_json(path).num_layers == 24


def test_rejects_binary_garbage(tmp_path):
    # Mirrors the field report: a ~22 KB file with an invalid 0xe0 byte at
    # offset 22361 — previously raised a raw UnicodeDecodeError.
    garbage = bytearray(b'{"dim": 1024, "num_heads": 16,')
    garbage.extend(b"\x00" * 22300)
    garbage.extend(b"\xe0\x80")  # invalid continuation bytes
    path = _write(tmp_path / "config.json", bytes(garbage))
    with pytest.raises(ValueError, match="not valid JSON"):
        _config_from_json(path)


def test_rejects_non_json_document(tmp_path):
    # e.g. a HuggingFace error page saved as config.json.
    path = _write(tmp_path / "config.json", "<!DOCTYPE html><html>…</html>")
    with pytest.raises(ValueError, match="not valid JSON"):
        _config_from_json(path)


@pytest.mark.parametrize(
    "payload",
    [
        json.dumps({"dim": 1024}),  # missing fields
        json.dumps({"dim": "1024", "num_heads": 16, "num_layers": 24, "card": 1395}),
        json.dumps([1, 2, 3]),  # not an object
        "not json at all",
        "",
    ],
)
def test_rejects_invalid_field_shapes(tmp_path, payload):
    path = _write(tmp_path / "config.json", payload)
    with pytest.raises(ValueError):
        _config_from_json(path)


# ---------------------------------------------------------------------------
# _resolve_config fallback chain
# ---------------------------------------------------------------------------


def test_corrupt_config_json_warns_and_falls_back_to_repo_name(tmp_path):
    weights = _write(tmp_path / "model.safetensors", b"weights")
    _write(weights.parent / "config.json", b"\xe0\x80\x00garbage")
    with pytest.warns(RuntimeWarning, match="Falling back"):
        cfg = _resolve_config("hf://sonic-coder/muscriptor-large/model.safetensors", weights)
    assert cfg == _CONFIGS["large"]


def test_html_error_page_config_warns_and_falls_back_to_legacy_tag(tmp_path):
    weights = _write(tmp_path / "muscriptor_0ac4ce03_350.safetensors", b"weights")
    _write(weights.parent / "config.json", "<html>429 Too Many Requests</html>")
    with pytest.warns(RuntimeWarning, match="not valid JSON"):
        cfg = _resolve_config("/local/only", weights)
    assert cfg == _CONFIGS["small"]


def test_missing_field_config_warns_and_falls_back_to_default(tmp_path):
    weights = _write(tmp_path / "unknown_checkpoint.safetensors", b"weights")
    _write(weights.parent / "config.json", json.dumps({"dim": 1}))
    with pytest.warns(RuntimeWarning, match="Falling back"):
        cfg = _resolve_config("/local/only", weights)
    assert cfg == _CONFIGS["large"]  # _DEFAULT_CONFIG


def test_valid_config_json_still_wins(tmp_path):
    weights = _write(tmp_path / "model.safetensors", b"weights")
    _write(weights.parent / "config.json", json.dumps(_valid_payload()))
    cfg = _resolve_config("hf://sonic-coder/muscriptor-small/model.safetensors", weights)
    assert cfg == _CONFIGS["medium"]  # from config.json, not the repo name


def test_size_from_repo_name_without_config_json(tmp_path):
    weights = _write(tmp_path / "model.safetensors", b"weights")
    assert (
        _resolve_config("hf://sonic-coder/muscriptor-medium/model.safetensors", weights)
        == _CONFIGS["medium"]
    )


def test_legacy_tag_without_config_json(tmp_path):
    weights = _write(tmp_path / "muscriptor_8f59580c_350.safetensors", b"weights")
    assert _resolve_config("/local/only", weights) == _CONFIGS["medium"]


def test_unknown_weights_default_to_large(tmp_path):
    weights = _write(tmp_path / "model.safetensors", b"weights")
    assert _resolve_config("/local/only", weights) == _CONFIGS["large"]
