import os
from types import SimpleNamespace

import pytest
import torch

import comfy.model_management


class Built(Exception):
    pass


@pytest.fixture
def cpu_loader(nodes, monkeypatch):
    """Loader on a CPU device with Triton importable; records use_triton and stops before any weights are read."""
    built = {}

    def fake_dit(turbo, use_triton, **kwargs):
        built["use_triton"] = use_triton
        raise Built

    def no_download(*args, **kwargs):
        raise AssertionError("unexpected download")

    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(nodes, "stream_block_sparse_attention", lambda *args: None)
    monkeypatch.setattr(nodes, "FlashVSRDiT", fake_dit)
    monkeypatch.setattr(nodes, "hf_hub_download", no_download)
    monkeypatch.setattr(os.path, "isfile", lambda path: True)
    return built


def test_own_needs_gpu(nodes, cpu_loader):
    with pytest.raises(RuntimeError, match="CUDA or ROCm"):
        nodes.FlashVSRPlusLoader.execute("turbo", "bf16", "own")


def test_auto_uses_comfy_attention_on_cpu(nodes, cpu_loader):
    with pytest.raises(Built):
        nodes.FlashVSRPlusLoader.execute("turbo", "bf16", "auto")
    assert cpu_loader["use_triton"] is False


def test_int8_missing_message(nodes, tmp_path):
    with pytest.raises(FileNotFoundError) as error:
        nodes._load_state_dict(str(tmp_path / "turbo" / "dit_int8.safetensors"), True)
    message = str(error.value)
    assert os.path.join(nodes.PACKAGE_ROOT, "convert_int8.py") in message
    assert "bf16" in message
