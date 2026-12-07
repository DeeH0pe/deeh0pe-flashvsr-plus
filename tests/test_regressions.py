import gc
import json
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


def test_rgba_input(nodes, monkeypatch):
    def fake_denoise(dit_patcher, lq, timeline, noise, prompt, cache_text_context, step, device, dtype):
        assert lq.shape[1] == 3
        return torch.zeros(noise.shape, dtype=dtype)

    def fake_decode(decoder, latents, lq, timeline, repeat, device, dtype):
        assert lq.shape[1] == 3
        yield 0, torch.zeros(1, 3, latents.shape[2] * 4 - 3, latents.shape[-2] * 8, latents.shape[-1] * 8, dtype=dtype)

    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda *args, **kwargs: None)
    monkeypatch.setattr(nodes, "_denoise", fake_denoise)
    monkeypatch.setattr(nodes, "_decode", fake_decode)
    pipe = {"mode": "turbo", "weights": "bf16", "dit": SimpleNamespace(model=None), "decoder": SimpleNamespace(model=None),
            "prompt": torch.zeros(1, 4096), "dtype": torch.bfloat16, "decoder_dtype": torch.float32}
    images = torch.rand(3, 8, 8, 4)
    out = nodes.FlashVSRPlusUpscale.execute(pipe, images, 1.0, "4", True, 1).result[0]
    assert out.shape == (3, 8, 8, 3)


class LQDecoder:
    """Returns its LQ frames in [0, 1], so every decoded frame shows the input frame it was conditioned on."""
    decoder = [None]

    def __call__(self, latents, cond, mem):
        return (cond.float() + 1) / 2


@pytest.mark.parametrize("vae_tiled", [False, True])
@pytest.mark.parametrize("compression", ["1", "2", "4"])
def test_output_frames_follow_input(nodes, monkeypatch, compression, vae_tiled):
    def fake_denoise(dit_patcher, lq, timeline, noise, prompt, cache_text_context, step, device, dtype):
        return torch.zeros(noise.shape, dtype=dtype)

    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda *args, **kwargs: None)
    monkeypatch.setattr(nodes, "_denoise", fake_denoise)
    pipe = {"mode": "turbo", "weights": "bf16", "dit": SimpleNamespace(model=None), "decoder": SimpleNamespace(model=LQDecoder()),
            "prompt": torch.zeros(1, 4096), "dtype": torch.bfloat16, "decoder_dtype": torch.float32}
    images = torch.rand(23, 8, 8, 3)
    out = nodes.FlashVSRPlusUpscale.execute(pipe, images, 1.0, compression, False, 1, False, 128, 24, vae_tiled, 32, 8).result[0]
    assert out.shape == images.shape
    torch.testing.assert_close(out, images, atol=1e-2, rtol=0)


def test_example_workflow_named_values():
    with open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "example_workflow", "flashvsr_plus_example_workflow.json"), encoding="utf-8") as f:
        workflow = json.load(f)
    for node in workflow["nodes"]:
        if not node["type"].startswith("FlashVSRPlus"):
            continue
        names = []
        for slot in node["inputs"]:
            if "widget" in slot:
                names.append(slot["name"])
                if slot["name"] == "seed":
                    names.append("control_after_generate")
        assert node["widgets_values_named"] == dict(zip(names, node["widgets_values"]))


def test_vae_mask_matches_tile_overlap(nodes, monkeypatch):
    def fake_denoise(dit_patcher, lq, timeline, noise, prompt, cache_text_context, step, device, dtype):
        return torch.zeros(noise.shape, dtype=dtype)

    overlaps = []

    def record_mask(height, width, overlap):
        overlaps.append(overlap)
        return create_feather_mask(height, width, overlap)

    create_feather_mask = nodes.create_feather_mask
    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda *args, **kwargs: None)
    monkeypatch.setattr(nodes, "_denoise", fake_denoise)
    monkeypatch.setattr(nodes, "create_feather_mask", record_mask)
    pipe = {"mode": "turbo", "weights": "bf16", "dit": SimpleNamespace(model=None), "decoder": SimpleNamespace(model=LQDecoder()),
            "prompt": torch.zeros(1, 4096), "dtype": torch.bfloat16, "decoder_dtype": torch.float32}
    images = torch.rand(5, 64, 64, 3)
    # scale 1.5: 64 px tiles -> 12 latents, overlap 24 px -> 36 output px -> 4 latents = 32 px
    out = nodes.FlashVSRPlusUpscale.execute(pipe, images, 1.5, "4", False, 1, False, 128, 24, True, 64, 24).result[0]
    assert out.shape == (5, 96, 96, 3)
    assert overlaps[-1] == 32


@pytest.mark.parametrize("frames, compression, latents", [(1, "4", 1), (5, "4", 2), (17, "4", 5), (23, "4", 7), (81, "4", 21), (23, "2", 12), (5, "1", 5)])
def test_padding_latents_are_not_decoded(nodes, monkeypatch, frames, compression, latents):
    decoded = []

    class CountingDecoder(LQDecoder):
        def __call__(self, latents, cond, mem):
            decoded.append(latents.shape[2])
            return super().__call__(latents, cond, mem)

    def fake_denoise(dit_patcher, lq, timeline, noise, prompt, cache_text_context, step, device, dtype):
        return torch.zeros(noise.shape, dtype=dtype)

    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda *args, **kwargs: None)
    monkeypatch.setattr(nodes, "_denoise", fake_denoise)
    pipe = {"mode": "turbo", "weights": "bf16", "dit": SimpleNamespace(model=None), "decoder": SimpleNamespace(model=CountingDecoder()),
            "prompt": torch.zeros(1, 4096), "dtype": torch.bfloat16, "decoder_dtype": torch.float32}
    images = torch.rand(frames, 8, 8, 3)
    out = nodes.FlashVSRPlusUpscale.execute(pipe, images, 1.0, compression, False, 1).result[0]
    assert sum(decoded) == latents
    torch.testing.assert_close(out, images, atol=1e-2, rtol=0)


def test_decoded_chunks_are_released(nodes, monkeypatch):
    alive = []

    class TrackingDecoder(LQDecoder):
        def __call__(self, latents, cond, mem):
            # a decoded 16-frame chunk before and after it is cropped to the 8x8 output
            alive.append(sum(type(t) is torch.Tensor and t is not cond and t.shape in ((1, 3, 16, 128, 128), (3, 16, 8, 8)) for t in gc.get_objects()))
            return super().__call__(latents, cond, mem)

    def fake_denoise(dit_patcher, lq, timeline, noise, prompt, cache_text_context, step, device, dtype):
        return torch.zeros(noise.shape, dtype=dtype)

    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda *args, **kwargs: None)
    monkeypatch.setattr(nodes, "_denoise", fake_denoise)
    pipe = {"mode": "turbo", "weights": "bf16", "dit": SimpleNamespace(model=None), "decoder": SimpleNamespace(model=TrackingDecoder()),
            "prompt": torch.zeros(1, 4096), "dtype": torch.bfloat16, "decoder_dtype": torch.float32}
    nodes.FlashVSRPlusUpscale.execute(pipe, torch.rand(45, 8, 8, 3), 1.0, "4", False, 1)
    assert alive == [0, 0, 0]


# peak bytes per output pixel of the real decoder on gfx1201, 512x512, 45 frames
@pytest.mark.parametrize("decoder_dtype, measured", [(torch.float16, 1984), (torch.bfloat16, 3011), (torch.float32, 3924)])
def test_decoder_memory_covers_dtype(nodes, monkeypatch, decoder_dtype, measured):
    required = []

    def fake_denoise(dit_patcher, lq, timeline, noise, prompt, cache_text_context, step, device, dtype):
        return torch.zeros(noise.shape, dtype=dtype)

    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda models, memory_required: required.append(memory_required))
    monkeypatch.setattr(nodes, "_denoise", fake_denoise)
    pipe = {"mode": "turbo", "weights": "bf16", "dit": SimpleNamespace(model=None), "decoder": SimpleNamespace(model=LQDecoder()),
            "prompt": torch.zeros(1, 4096), "dtype": torch.bfloat16, "decoder_dtype": decoder_dtype}
    nodes.FlashVSRPlusUpscale.execute(pipe, torch.rand(1, 8, 8, 3), 1.0, "4", False, 1)
    assert required[-1] >= 128 * 128 * measured
