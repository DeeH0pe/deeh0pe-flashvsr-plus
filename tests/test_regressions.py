import asyncio
import gc
import importlib.util
import json
import os
import re
import sys
from types import SimpleNamespace

import psutil
import pytest
import torch
from aiohttp import test_utils, web

import comfy.model_management
import comfy.ops
import comfy.system_memory
import comfy.utils
import folder_paths
from app.custom_node_manager import CustomNodeManager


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


def test_int8_message_command_reads_the_models_folder(nodes, monkeypatch, tmp_path):
    """The command in the message has to convert the file the loader looks for, also with --models-directory."""
    missing = tmp_path / "my models" / "FlashVSR_Plus" / "turbo" / "dit_int8.safetensors"
    with pytest.raises(FileNotFoundError) as error:
        nodes._load_state_dict(str(missing), True)
    script, mode, root = re.search(r'python "(.+)" (\w+) "(.+)"$', str(error.value)).groups()
    spec = importlib.util.spec_from_file_location("convert_int8", script)
    convert_int8 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(convert_int8)

    def stop(path):
        raise Built(path)

    monkeypatch.setattr(convert_int8, "load_file", stop)
    with pytest.raises(Built) as read:
        convert_int8.convert(mode, root)
    assert read.value.args[0] == str(missing.with_name("dit.safetensors"))


def test_rgba_input(nodes, monkeypatch):
    def fake_denoise(dit_patcher, lq, timeline, noise, context_kv, step, device, dtype, ram_share):
        assert lq.shape[1] == 3
        return torch.zeros(noise.shape, dtype=dtype)

    def fake_decode(decoder, latents, lq, timeline, repeat, device, dtype):
        assert lq.shape[1] == 3
        yield 0, torch.zeros(1, 3, latents.shape[2] * 4 - 3, latents.shape[-2] * 8, latents.shape[-1] * 8, dtype=dtype)

    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda *args, **kwargs: None)
    monkeypatch.setattr(nodes, "_denoise", fake_denoise)
    monkeypatch.setattr(nodes, "_decode", fake_decode)
    pipe = {"mode": "turbo", "weights": "bf16", "dit": SimpleNamespace(model=SimpleNamespace(context_kv=lambda context: None)), "decoder": SimpleNamespace(model=None),
            "prompt": torch.zeros(1, 4096), "dtype": torch.bfloat16, "lq_dtype": torch.float16, "decoder_dtype": torch.float32}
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
    def fake_denoise(dit_patcher, lq, timeline, noise, context_kv, step, device, dtype, ram_share):
        return torch.zeros(noise.shape, dtype=dtype)

    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda *args, **kwargs: None)
    monkeypatch.setattr(nodes, "_denoise", fake_denoise)
    pipe = {"mode": "turbo", "weights": "bf16", "dit": SimpleNamespace(model=SimpleNamespace(context_kv=lambda context: None)), "decoder": SimpleNamespace(model=LQDecoder()),
            "prompt": torch.zeros(1, 4096), "dtype": torch.bfloat16, "lq_dtype": torch.float16, "decoder_dtype": torch.float32}
    images = torch.rand(23, 8, 8, 3)
    out = nodes.FlashVSRPlusUpscale.execute(pipe, images, 1.0, compression, False, 1, False, 128, 24, vae_tiled, 32, 8).result[0]
    assert out.shape == images.shape
    torch.testing.assert_close(out, images, atol=1e-2, rtol=0)


def test_output_size_is_even(nodes, monkeypatch):
    # video encoders such as libx264 (yuv420) fail on odd sizes, e.g. 518 x2.5 = 1295
    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda *args, **kwargs: None)
    monkeypatch.setattr(nodes, "_denoise", lambda dit_patcher, lq, timeline, noise, *args: torch.zeros(noise.shape))
    pipe = {"mode": "turbo", "weights": "bf16", "dit": SimpleNamespace(model=SimpleNamespace(context_kv=lambda context: None)), "decoder": SimpleNamespace(model=LQDecoder()),
            "prompt": torch.zeros(1, 4096), "dtype": torch.bfloat16, "lq_dtype": torch.float16, "decoder_dtype": torch.float32}
    out = nodes.FlashVSRPlusUpscale.execute(pipe, torch.rand(5, 7, 9, 3), 1.0, "4", False, 1).result[0]
    assert out.shape == (5, 8, 10, 3)


@pytest.fixture
def lq_upscale(nodes, monkeypatch):
    """Upscale node whose output shows the LQ frames the model was conditioned on."""
    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda *args, **kwargs: None)
    monkeypatch.setattr(nodes, "_denoise", lambda dit_patcher, lq, timeline, noise, *args: torch.zeros(noise.shape))
    pipe = {"mode": "turbo", "weights": "bf16", "dit": SimpleNamespace(model=SimpleNamespace(context_kv=lambda context: None)), "decoder": SimpleNamespace(model=LQDecoder()),
            "prompt": torch.zeros(1, 4096), "dtype": torch.bfloat16, "lq_dtype": torch.float16, "decoder_dtype": torch.float32}
    return lambda images, **kwargs: nodes.FlashVSRPlusUpscale.execute(pipe, images, 1.0, "4", False, 1, **kwargs).result[0]


def test_resize_factor_averages_the_area(lq_upscale):
    images = torch.rand(5, 16, 24, 3)
    out = lq_upscale(images, resize_factor=0.5)
    assert out.shape == (5, 8, 12, 3)
    torch.testing.assert_close(out, images.unflatten(2, (12, 2)).unflatten(1, (8, 2)).mean(dim=(2, 4)), atol=1e-2, rtol=0)


def test_resize_factor_size_has_no_float_error(lq_upscale):
    # 90 * 0.7 = 62.99999999999999 is 63, rounded up to even
    assert lq_upscale(torch.rand(1, 90, 20, 4), resize_factor=0.7).shape == (1, 64, 14, 3)


def test_resize_factor_one_changes_nothing(lq_upscale):
    images = torch.rand(5, 8, 12, 3)
    assert torch.equal(lq_upscale(images, resize_factor=1.0), lq_upscale(images))


@pytest.mark.parametrize("factor, info", [(0.5, "x0.5 (area), 24x16 -> 12x8"), (1.0, "off")])
def test_resize_factor_is_logged(lq_upscale, caplog, factor, info):
    with caplog.at_level("INFO"):
        lq_upscale(torch.rand(1, 16, 24, 3), resize_factor=factor)
    assert f"FlashVSR+: input downscale {info}" in caplog.messages


def test_example_workflow_named_values():
    with open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "example_workflows", "flashvsr_plus_example_workflow.json"), encoding="utf-8") as f:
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


def test_example_workflow_trims_the_video():
    with open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "example_workflows", "flashvsr_plus_example_workflow.json"), encoding="utf-8") as f:
        workflow = json.load(f)
    subgraph, = workflow["definitions"]["subgraphs"]
    nodes = {node["id"]: node for node in workflow["nodes"]}
    trim, = (node for node in workflow["nodes"] if node["type"] == subgraph["id"])
    assert [slot.get("label", slot["name"]) for slot in trim["inputs"]] == ["video", "trim_video", "trim_start_time", "duration"]
    assert trim["widgets_values"] == [False, 0, 0]
    assert trim["widgets_values_named"] == {"switch": False, "start_time": 0, "duration": 0}

    for link, origin, origin_slot, target, target_slot, _ in workflow["links"]:
        assert link in nodes[origin]["outputs"][origin_slot]["links"]
        assert nodes[target]["inputs"][target_slot]["link"] == link
    routes = {(nodes[origin]["type"], nodes[target]["type"]) for _, origin, _, target, _, _ in workflow["links"]}
    assert {("LoadVideo", trim["type"]), (trim["type"], "GetVideoComponents")} <= routes

    inner = {node["id"]: node for node in subgraph["nodes"]}
    wires = set()
    for link in subgraph["links"]:
        if link["origin_id"] == subgraph["inputNode"]["id"]:
            origin = subgraph["inputs"][link["origin_slot"]]
            assert link["id"] in origin["linkIds"]
            origin = origin["name"]
        else:
            origin = inner[link["origin_id"]]
            assert link["id"] in origin["outputs"][link["origin_slot"]]["links"]
            origin = origin["type"]
        if link["target_id"] == subgraph["outputNode"]["id"]:
            assert link["id"] in subgraph["outputs"][link["target_slot"]]["linkIds"]
            wires.add((origin, "output"))
        else:
            target = inner[link["target_id"]]
            slot = target["inputs"][link["target_slot"]]
            assert slot["link"] == link["id"]
            wires.add((origin, f"{target['type']}.{slot['name']}"))
    assert wires == {("video", "Video Slice.video"), ("start_time", "Video Slice.start_time"), ("duration", "Video Slice.duration"),
                     ("video", "ComfySwitchNode.on_false"), ("Video Slice", "ComfySwitchNode.on_true"), ("switch", "ComfySwitchNode.switch"),
                     ("ComfySwitchNode", "output")}


def test_vae_mask_matches_tile_overlap(nodes, monkeypatch):
    def fake_denoise(dit_patcher, lq, timeline, noise, context_kv, step, device, dtype, ram_share):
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
    pipe = {"mode": "turbo", "weights": "bf16", "dit": SimpleNamespace(model=SimpleNamespace(context_kv=lambda context: None)), "decoder": SimpleNamespace(model=LQDecoder()),
            "prompt": torch.zeros(1, 4096), "dtype": torch.bfloat16, "lq_dtype": torch.float16, "decoder_dtype": torch.float32}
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

    def fake_denoise(dit_patcher, lq, timeline, noise, context_kv, step, device, dtype, ram_share):
        return torch.zeros(noise.shape, dtype=dtype)

    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda *args, **kwargs: None)
    monkeypatch.setattr(nodes, "_denoise", fake_denoise)
    pipe = {"mode": "turbo", "weights": "bf16", "dit": SimpleNamespace(model=SimpleNamespace(context_kv=lambda context: None)), "decoder": SimpleNamespace(model=CountingDecoder()),
            "prompt": torch.zeros(1, 4096), "dtype": torch.bfloat16, "lq_dtype": torch.float16, "decoder_dtype": torch.float32}
    images = torch.rand(frames, 8, 8, 3)
    out = nodes.FlashVSRPlusUpscale.execute(pipe, images, 1.0, compression, False, 1).result[0]
    assert sum(decoded) == latents
    torch.testing.assert_close(out, images, atol=1e-2, rtol=0)


@pytest.mark.parametrize("vae_tiled", [False, True])
def test_decoder_skips_the_spatial_padding(nodes, monkeypatch, vae_tiled):
    # 136x72 px are padded to 256x128 for the DiT, the decoder only needs the output and its margin
    decoded = []

    class ShapeDecoder(LQDecoder):
        def __call__(self, latents, cond, mem):
            assert cond.shape[-2:] == (latents.shape[-2] * 8, latents.shape[-1] * 8)
            decoded.append(latents.shape[-2:])
            return super().__call__(latents, cond, mem)

    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda *args, **kwargs: None)
    monkeypatch.setattr(nodes, "_denoise", lambda dit_patcher, lq, timeline, noise, *args: torch.zeros(noise.shape))
    pipe = {"mode": "turbo", "weights": "bf16", "dit": SimpleNamespace(model=SimpleNamespace(context_kv=lambda context: None)), "decoder": SimpleNamespace(model=ShapeDecoder()),
            "prompt": torch.zeros(1, 4096), "dtype": torch.bfloat16, "lq_dtype": torch.float16, "decoder_dtype": torch.float32}
    images = torch.rand(1, 72, 136, 3)
    out = nodes.FlashVSRPlusUpscale.execute(pipe, images, 1.0, "4", False, 1, vae_tiled=vae_tiled, vae_tile_size=64, vae_overlap=16).result[0]
    torch.testing.assert_close(out, images, atol=1e-2, rtol=0)
    # 9x17 latents and a margin of 2, tiles of 8 latents every 6
    assert decoded == ([(8, 8)] * 2 * 3 if vae_tiled else [(11, 19)])


def test_decoded_chunks_are_released(nodes, monkeypatch):
    alive = []

    class TrackingDecoder(LQDecoder):
        def __call__(self, latents, cond, mem):
            # a decoded 16-frame chunk before and after it is cropped to the 8x8 output
            alive.append(sum(type(t) is torch.Tensor and t is not cond and t.shape in ((1, 3, 16, 24, 24), (3, 16, 8, 8)) for t in gc.get_objects()))
            return super().__call__(latents, cond, mem)

    def fake_denoise(dit_patcher, lq, timeline, noise, context_kv, step, device, dtype, ram_share):
        return torch.zeros(noise.shape, dtype=dtype)

    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda *args, **kwargs: None)
    monkeypatch.setattr(nodes, "_denoise", fake_denoise)
    pipe = {"mode": "turbo", "weights": "bf16", "dit": SimpleNamespace(model=SimpleNamespace(context_kv=lambda context: None)), "decoder": SimpleNamespace(model=TrackingDecoder()),
            "prompt": torch.zeros(1, 4096), "dtype": torch.bfloat16, "lq_dtype": torch.float16, "decoder_dtype": torch.float32}
    nodes.FlashVSRPlusUpscale.execute(pipe, torch.rand(45, 8, 8, 3), 1.0, "4", False, 1)
    assert alive == [0, 0, 0]


def test_output_is_allocated_after_the_dit(nodes, monkeypatch):
    # _kv_caches sizes the K/V cache RAM share from the free RAM, an output allocated before the DiT left the caches in VRAM
    alive = []

    def fake_denoise(dit_patcher, lq, timeline, noise, context_kv, step, device, dtype, ram_share):
        alive.append(sum(type(t) is torch.Tensor and t.shape == (45, 16, 16, 3) for t in gc.get_objects()))
        return torch.zeros(noise.shape, dtype=dtype)

    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda *args, **kwargs: None)
    monkeypatch.setattr(nodes, "_denoise", fake_denoise)
    pipe = {"mode": "turbo", "weights": "bf16", "dit": SimpleNamespace(model=SimpleNamespace(context_kv=lambda context: None)), "decoder": SimpleNamespace(model=LQDecoder()),
            "prompt": torch.zeros(1, 4096), "dtype": torch.bfloat16, "lq_dtype": torch.float16, "decoder_dtype": torch.float32}
    nodes.FlashVSRPlusUpscale.execute(pipe, torch.rand(45, 8, 8, 3), 2.0, "4", False, 1)
    assert alive == [0]


# peak bytes per output pixel of the real decoder on gfx1201, 512x512, 45 frames
@pytest.mark.parametrize("decoder_dtype, measured", [(torch.float16, 1984), (torch.bfloat16, 3011), (torch.float32, 3924)])
def test_decoder_memory_covers_dtype(nodes, monkeypatch, decoder_dtype, measured):
    required = []

    def fake_denoise(dit_patcher, lq, timeline, noise, context_kv, step, device, dtype, ram_share):
        return torch.zeros(noise.shape, dtype=dtype)

    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda models, memory_required, **kwargs: required.append(memory_required))
    monkeypatch.setattr(nodes, "_denoise", fake_denoise)
    pipe = {"mode": "turbo", "weights": "bf16", "dit": SimpleNamespace(model=SimpleNamespace(context_kv=lambda context: None)), "decoder": SimpleNamespace(model=LQDecoder()),
            "prompt": torch.zeros(1, 4096), "dtype": torch.bfloat16, "lq_dtype": torch.float16, "decoder_dtype": decoder_dtype}
    nodes.FlashVSRPlusUpscale.execute(pipe, torch.rand(1, 128, 128, 3), 1.0, "4", False, 1)
    assert required[-1] >= 128 * 128 * measured


class NoLQProjection(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()

    def stream_forward(self, video_clip, state):
        return []


def dit_weights(size):
    """Placeholder for bf16 weights of that size, which DynamicVRAM keeps in the float32 of the checkpoint."""
    return torch.nn.Parameter(torch.empty(size // 2, dtype=torch.float32, device="meta"))


def denoise_tiny(nodes, monkeypatch, device, turbo=False, chunks=4, step=lambda: None, dtype=torch.float32, dynamic=False, weights=None, evictable=0):
    """_denoise with a small random DiT on a 256x256 clip. weights is a placeholder for more weights and evictable the VRAM that DynamicVRAM can free."""
    monkeypatch.setattr(sys.modules["flashvsr_plus.models.dit"], "LQProjection", NoLQProjection)
    dit = nodes.FlashVSRDiT(turbo, False, dim=48, ffn_dim=96, text_dim=32, num_heads=4, num_layers=3, dtype=torch.float32, operations=comfy.ops.disable_weight_init)
    generator = torch.Generator().manual_seed(0)
    dit.load_state_dict({k: torch.randn(v.shape, generator=generator) * 0.1 for k, v in dit.state_dict().items()})
    dit.to(device, dtype).register_parameter("placeholder", weights)
    patcher = SimpleNamespace(model=dit, is_dynamic=lambda: dynamic, model_size=lambda: comfy.model_management.module_size(dit),
                              get_free_memory=lambda device: comfy.model_management.get_free_memory(device) + evictable)
    frames = 1 + chunks * nodes.CHUNK_FRAMES
    noise = torch.randn(1, 16, chunks * nodes.CHUNK_LATENTS, 32, 32, generator=generator)
    with torch.inference_mode():
        return nodes._denoise(patcher, nodes._LQFrames(torch.zeros(1, 64, 64, 3), (256, 256, 0, 0), device, dtype), [0] * frames, noise, dit.context_kv(torch.randn(1, 8, 32, generator=generator).to(device, dtype)), step, device, dtype, nodes._cache_ram(device))


# K and V of one temporal window (2 latent frames) of the tiny DiT in float32
TINY_WINDOW_BYTES = 2 * 2 * 16 * 16 * 48 * 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_kv_cache_leaves_full_vram(nodes, monkeypatch):
    device = torch.device("cuda")
    allocated = []
    monkeypatch.setattr(comfy.model_management, "get_free_memory", lambda *args, **kwargs: 0)
    denoise_tiny(nodes, monkeypatch, device, step=lambda: allocated.append(torch.cuda.memory_allocated(device)))
    # the last chunk writes no cache, so it shows what a run without cached K/V holds
    assert max(allocated) - allocated[-1] < TINY_WINDOW_BYTES


def test_dit_memory_fits_16gb_card(nodes, monkeypatch):
    required = []

    def load_models_gpu(models, memory_required, **kwargs):
        required.append(memory_required)
        raise Built

    weights = 3256 << 20
    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cuda"))
    monkeypatch.setattr(comfy.model_management, "get_total_memory", lambda *args, **kwargs: 16 << 30)
    monkeypatch.setattr(comfy.model_management, "extra_reserved_memory", lambda: 0)
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", load_models_gpu)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(total=64 << 30, available=50 << 30))
    pipe = {"mode": "base", "weights": "bf16", "dit": SimpleNamespace(model=torch.nn.ParameterList([dit_weights(weights)])), "dtype": torch.bfloat16, "lq_dtype": torch.float16, "decoder_dtype": torch.float16}
    with pytest.raises(Built):
        nodes.FlashVSRPlusUpscale.execute(pipe, torch.rand(1, 240, 518, 3), 4.0, "4", False, 1, vae_tiled=True)
    assert required[0] + weights < 16 << 30


@pytest.fixture
def cache_in_ram(nodes, monkeypatch):
    """Offload on the CPU, the block caches get the returned number of bytes of RAM."""
    ram = {"bytes": 1 << 40}
    monkeypatch.setattr(comfy.model_management, "get_free_memory", lambda *args, **kwargs: 0)
    monkeypatch.setattr(nodes, "_cache_ram", lambda device: ram["bytes"])
    return ram


def record_caches(nodes, monkeypatch):
    caches = []
    kv_caches = nodes._kv_caches
    monkeypatch.setattr(nodes, "_kv_caches", lambda *args: caches.extend(kv_caches(*args)) or caches)
    return caches


@pytest.mark.parametrize("turbo", [False, True])
def test_kv_cache_in_ram_keeps_latents(nodes, monkeypatch, cache_in_ram, turbo):
    caches = record_caches(nodes, monkeypatch)
    in_ram = denoise_tiny(nodes, monkeypatch, torch.device("cpu"), turbo)
    assert [cache.offload for cache in caches] == [True] * 3
    caches.clear()
    cache_in_ram["bytes"] = 0
    on_device = denoise_tiny(nodes, monkeypatch, torch.device("cpu"), turbo)
    assert [cache.offload for cache in caches] == [False] * 3
    assert torch.equal(in_ram, on_device)
    # the cached windows have to reach the next chunk for this comparison to mean anything
    monkeypatch.setattr(sys.modules["flashvsr_plus.models.kv_cache"].BlockKVCache, "prepend", lambda self, index, windows: windows)
    assert not torch.equal(denoise_tiny(nodes, monkeypatch, torch.device("cpu"), turbo), on_device)


def test_kv_cache_ram_limit(nodes, monkeypatch, cache_in_ram):
    caches = record_caches(nodes, monkeypatch)
    cache_in_ram["bytes"] = 0
    on_device = denoise_tiny(nodes, monkeypatch, torch.device("cpu"))
    caches.clear()
    # room for two of the three blocks
    cache_in_ram["bytes"] = 8 * TINY_WINDOW_BYTES
    assert torch.equal(denoise_tiny(nodes, monkeypatch, torch.device("cpu")), on_device)
    assert [cache.offload for cache in caches] == [True, True, False]


def test_kv_cache_ram_share(nodes, monkeypatch):
    # 60% of 64 GiB is 38.4 GiB
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(total=64 << 30, available=44 << 30))
    assert nodes._cache_ram(torch.device("cuda")) == pytest.approx(18.4 * (1 << 30))
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(total=64 << 30, available=20 << 30))
    assert nodes._cache_ram(torch.device("cuda")) == 0
    assert nodes._cache_ram(torch.device("cpu")) == 0


def test_kv_cache_unpinned_after_interrupt(nodes, monkeypatch, cache_in_ram):
    pinned = []
    monkeypatch.setattr(comfy.model_management, "pin_memory", lambda tensor, evict_active=True: pinned.append(tensor.data_ptr()) or True)
    monkeypatch.setattr(comfy.model_management, "unpin_memory", lambda tensor: pinned.remove(tensor.data_ptr()))

    def interrupt():
        assert len(pinned) == 6
        raise comfy.model_management.InterruptProcessingException

    with pytest.raises(comfy.model_management.InterruptProcessingException):
        denoise_tiny(nodes, monkeypatch, torch.device("cpu"), step=interrupt)
    assert not pinned


def test_cache_windows_match_model(nodes, monkeypatch):
    monkeypatch.setattr(sys.modules["flashvsr_plus.models.dit"], "LQProjection", NoLQProjection)
    for mode in nodes.MODES:
        dit = nodes.FlashVSRDiT(mode == "turbo", False, dtype=torch.bfloat16, device="meta", operations=comfy.ops.disable_weight_init)
        assert sum(block.self_attn.cache_windows for block in dit.blocks) == nodes.CACHE_WINDOWS[mode]
        assert dit.dim == 1536


# the weights of a dynamic model are loaded during the first chunk, and evictable weights count as used VRAM
@pytest.mark.parametrize("free, evictable, offload", [(3 << 30, 0, True), (0, 3 << 30, True), (5 << 30, 0, False), (0, 5 << 30, False)])
def test_kv_cache_dynamic_vram(nodes, monkeypatch, cache_in_ram, free, evictable, offload):
    caches = record_caches(nodes, monkeypatch)
    monkeypatch.setattr(comfy.model_management, "get_free_memory", lambda *args, **kwargs: free)
    monkeypatch.setattr(comfy.model_management, "extra_reserved_memory", lambda: 0)
    denoise_tiny(nodes, monkeypatch, torch.device("cpu"), chunks=2, dtype=torch.bfloat16, dynamic=True, weights=dit_weights(3 << 30), evictable=evictable)
    assert [cache.offload for cache in caches] == [offload] * 3


def test_kv_cache_ram_container_limit(nodes, monkeypatch):
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(total=64 << 30, available=50 << 30))
    monkeypatch.setattr(comfy.system_memory, "_limited", lambda host_total: [(16 << 30, "container")])
    monkeypatch.setattr(comfy.system_memory, "_working_set_in", lambda directory: 6 << 30)
    # 60% of 16 GiB is 9.6 GiB
    assert nodes._cache_ram(torch.device("cuda")) == pytest.approx(3.6 * (1 << 30))


def test_dit_weights_stay_loaded_for_cache(nodes, monkeypatch):
    requests = []

    def load_models_gpu(models, memory_required=0, minimum_memory_required=None):
        requests.append((memory_required, memory_required if minimum_memory_required is None else minimum_memory_required))
        raise Built

    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cuda"))
    monkeypatch.setattr(comfy.model_management, "get_total_memory", lambda *args, **kwargs: 17 << 30)
    monkeypatch.setattr(comfy.model_management, "extra_reserved_memory", lambda: 0)
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", load_models_gpu)
    pipe = {"mode": "base", "weights": "bf16", "dit": SimpleNamespace(model=torch.nn.ParameterList([dit_weights(3256 << 20)])), "dtype": torch.bfloat16, "lq_dtype": torch.float16, "decoder_dtype": torch.float16}
    working_set = nodes._dit_memory(1024, 2176)
    cache = nodes._cache_memory(90, 1024, 2176, 1536, torch.bfloat16)
    for available, minimum in ((50 << 30, working_set), (20 << 30, working_set + cache)):
        monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(total=64 << 30, available=available))
        with pytest.raises(Built):
            nodes.FlashVSRPlusUpscale.execute(pipe, torch.rand(1, 240, 518, 3), 4.0, "4", False, 1)
        assert requests[-1] == (working_set + cache, minimum)


@pytest.mark.parametrize("rows,cols,local_range,static", [(3, 3, 3, False), (4, 4, 3, True), (5, 8, 3, True), (4, 4, 11, False)])
def test_static_mask_matches_scores(nodes, monkeypatch, rows, cols, local_range, static):
    sparse = sys.modules["flashvsr_plus.models.sparse"]
    q, k = torch.randn(1, 2, 2 * rows * cols, 8, 16), torch.randn(1, 2, 3 * rows * cols, 8, 16)
    args = (q, k, (2, rows, cols), int((rows * cols) ** 2 * 2.5) - 1, local_range)
    mask = sparse.stream_block_mask(*args)
    candidates = sparse._candidate_mask(q.shape[2], k.shape[2], rows, cols, local_range, "cpu")
    assert bool((mask == candidates).all()) == static
    # without the shortcut
    monkeypatch.setattr(sparse, "_local_pairs", lambda size, local_range: 1 << 20)
    assert torch.equal(mask, sparse.stream_block_mask(*args))


def test_lq_conv_matches_conv3d(nodes):
    conditioning = sys.modules["flashvsr_plus.models.conditioning"]
    conv = comfy.ops.disable_weight_init.Conv3d(6, 8, kernel_size=(4, 3, 3), stride=(2, 1, 1))
    torch.nn.init.normal_(conv.weight)
    torch.nn.init.normal_(conv.bias)
    x, cache = torch.randn(1, 6, 16, 5, 7), torch.randn(1, 6, 2, 5, 7)
    for c, front in ((None, 2), (cache, 0)):
        padded = torch.nn.functional.pad(x if c is None else torch.cat([c, x], dim=2), (1, 1, 1, 1, front, 0), mode="replicate")
        torch.testing.assert_close(conditioning.causal_conv(conv, x, c), conv(padded), atol=1e-4, rtol=1e-4)


def test_decoder_matches_plain_layer_order(nodes):
    """Two chunks against every layer in checkpoint order, one frame at a time."""
    decoder_module = sys.modules["flashvsr_plus.models.decoder"]
    torch.manual_seed(0)
    decoder = nodes.TinyDecoder(False)
    for p in decoder.parameters():
        torch.nn.init.normal_(p, std=0.5 / max(p[0].numel(), 1) ** 0.5)
    latents, cond = torch.randn(1, 16, 3, 2, 2), torch.rand(1, 3, 9, 16, 16)

    def plain(latents, cond, mem):
        frames = list(torch.cat([decoder_module.pixel_unshuffle_cond(cond), latents.transpose(1, 2)], dim=2)[0].split(1))
        for i, block in enumerate(decoder.decoder):
            if isinstance(block, decoder_module.MemBlock):
                past = [torch.zeros_like(frames[0]) if mem[i] is None else mem[i]] + frames[:-1]
                mem[i] = frames[-1]
                frames = [block(x, p) for x, p in zip(frames, past)]
            else:
                frames = [y for x in frames for y in block(x.clone()).split(1)]
        return torch.stack(frames, dim=2)

    mem, plain_mem = [None] * len(decoder.decoder), [None] * len(decoder.decoder)
    with torch.inference_mode():
        for a, b, start, stop, skip in ((0, 2, 0, 5, 3), (2, 3, 5, 9, 0)):
            chunk = latents[:, :, a:b], cond[:, :, start:stop]
            torch.testing.assert_close(decoder(*chunk, mem), plain(*chunk, plain_mem)[:, :, skip:], atol=1e-5, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA or ROCm GPU")
def test_rms_rope_matches_plain_ops(nodes):
    kernels = pytest.importorskip("flashvsr_plus.models.triton_attention")
    device = torch.device("cuda")
    generator = torch.Generator(device).manual_seed(0)
    x = torch.randn(2, 256, 1536, device=device, dtype=torch.bfloat16, generator=generator) * 3
    weight = torch.rand(1536, device=device, dtype=torch.bfloat16, generator=generator) + 0.5
    freqs = sys.modules["flashvsr_plus.models.embeddings"].rope_freqs_3d((4, 8, 8), 128, device, temporal_offset=4)
    normed = torch.nn.functional.rms_norm(x.float(), (1536,), weight.float(), 1e-6).view(2, 256, 12, 64, 2)
    expected = (freqs.movedim(1, 2).float() @ normed.unsqueeze(-1)).squeeze(-1).flatten(2)
    out = kernels.rms_rope_(x, weight, freqs.contiguous(), 1e-6)
    assert out is x
    torch.testing.assert_close(out.float(), expected, atol=1e-3, rtol=5e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_decoder_triton_matches_plain_ops(nodes):
    """The split-concat MemBlocks with the Triton bias/residual/ReLU pass against the plain blocks, two chunks."""
    if sys.modules["flashvsr_plus.models.decoder"].bias_relu_ is None:
        pytest.skip("needs Triton")
    torch.manual_seed(0)
    plain, fused = nodes.TinyDecoder(False), nodes.TinyDecoder(True)
    for p in plain.parameters():
        torch.nn.init.normal_(p, std=0.5 / max(p[0].numel(), 1) ** 0.5)
    fused.load_state_dict(plain.state_dict())
    plain, fused = plain.cuda(), fused.cuda()
    latents, cond = torch.randn(1, 16, 3, 5, 7, device="cuda"), torch.rand(1, 3, 9, 40, 56, device="cuda")
    mem, fused_mem = [None] * len(plain.decoder), [None] * len(plain.decoder)
    with torch.inference_mode():
        for a, b, start, stop in ((0, 2, 0, 5), (2, 3, 5, 9)):
            chunk = latents[:, :, a:b], cond[:, :, start:stop]
            torch.testing.assert_close(fused(*chunk, fused_mem), plain(*chunk, mem), atol=1e-4, rtol=1e-3)


def test_color_correction_keeps_detail_of_generated(nodes):
    video = sys.modules["flashvsr_plus.video"]
    generated, reference = torch.rand(1, 3, 2, 40, 40) * 0.4 + 0.3, torch.rand(1, 3, 2, 40, 40) * 0.4 + 0.3
    content, style = generated[0].transpose(0, 1), reference[0].transpose(0, 1)
    expected = (content - video._low_frequency(content, 5) + video._low_frequency(style, 5)).clamp(0, 1).transpose(0, 1)[None]
    torch.testing.assert_close(video.wavelet_color_correction(generated, reference), expected, atol=1e-6, rtol=0)


@pytest.mark.parametrize("axis", [0, 1])
def test_tile_blend_reaches_frame_edges(nodes, monkeypatch, axis):
    """Tiles that only differ along one axis have to blend the same way everywhere along the other one."""
    def fake_denoise(dit_patcher, lq, timeline, noise, context_kv, step, device, dtype, ram_share):
        return torch.zeros(noise.shape, dtype=dtype)

    def fake_decode(decoder, latents, lq, timeline, repeat, device, dtype):
        yield 0, torch.full((1, 3, 1, *lq.shape[-2:]), lq.region[axis].start / 256)

    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda *args, **kwargs: None)
    monkeypatch.setattr(nodes, "_denoise", fake_denoise)
    monkeypatch.setattr(nodes, "_decode", fake_decode)
    pipe = {"mode": "turbo", "weights": "bf16", "dit": SimpleNamespace(model=SimpleNamespace(context_kv=lambda context: None)), "decoder": SimpleNamespace(model=None),
            "prompt": torch.zeros(1, 4096), "dtype": torch.bfloat16, "lq_dtype": torch.float16, "decoder_dtype": torch.float32}
    out = nodes.FlashVSRPlusUpscale.execute(pipe, torch.rand(1, 64, 64, 3), 4.0, "4", False, 1, vae_tiled=True, vae_tile_size=32, vae_overlap=8).result[0]
    lines = out[0, :, :, 0].movedim(axis, 1)
    assert lines[0].unique().numel() > 2
    torch.testing.assert_close(lines, lines[128:129].expand_as(lines), atol=1e-5, rtol=0)


def test_feather_ramp_spans_overlap_on_thin_tiles(nodes):
    """A clip thinner than one tile is tiled along the other axis only, the blend there has to use the full overlap."""
    thin, square = nodes.create_feather_mask(16, 32, 12), nodes.create_feather_mask(32, 32, 12)
    torch.testing.assert_close(thin[8], square[16], atol=0, rtol=0)


def test_empty_image_batch_is_rejected_before_loading(nodes, monkeypatch):
    def fake_denoise(dit_patcher, lq, timeline, noise, context_kv, step, device, dtype, ram_share):
        return torch.zeros(noise.shape, dtype=dtype)

    loaded = []
    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda *args, **kwargs: loaded.append(args))
    monkeypatch.setattr(nodes, "_denoise", fake_denoise)
    pipe = {"mode": "turbo", "weights": "bf16", "dit": SimpleNamespace(model=SimpleNamespace(context_kv=lambda context: None)), "decoder": SimpleNamespace(model=LQDecoder()),
            "prompt": torch.zeros(1, 4096), "dtype": torch.bfloat16, "lq_dtype": torch.float16, "decoder_dtype": torch.float32}
    with pytest.raises(ValueError, match="frame"):
        nodes.FlashVSRPlusUpscale.execute(pipe, torch.zeros(0, 8, 8, 3), 1.0, "4", False, 1)
    assert loaded == []


def test_decoder_weights_are_cast_at_load(nodes, monkeypatch):
    loaded = {}

    def record_patcher(module, sd, load_device, offload_device, name):
        loaded[name] = {v.dtype for v in sd.values()}

    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(comfy.model_management, "vae_dtype", lambda *args: torch.float16)
    monkeypatch.setattr(os.path, "isfile", lambda path: True)
    monkeypatch.setattr(comfy.utils, "load_torch_file", lambda path: {"weight": torch.zeros(1)})
    monkeypatch.setattr(nodes, "FlashVSRDiT", lambda *args, **kwargs: None)
    monkeypatch.setattr(nodes, "_patcher", record_patcher)
    nodes.FlashVSRPlusLoader.execute("turbo", "bf16", "comfy")
    assert loaded["TCDecoder.ckpt"] == {torch.float16}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_time_embedding_without_fp64_device(nodes, monkeypatch):
    """Devices without float64 (MPS, Intel XPU) must not get a float64 tensor."""
    embeddings = sys.modules["flashvsr_plus.models.embeddings"]
    on_device = []

    class RecordFloat64(torch.utils._python_dispatch.TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if isinstance(out, torch.Tensor) and out.dtype == torch.float64 and out.device.type != "cpu":
                on_device.append(func)
            return out

    monkeypatch.setattr(comfy.model_management, "supports_fp64", lambda device=None: False)
    timestep = torch.tensor([999.0], device="cuda", dtype=torch.bfloat16)
    expected = embeddings.sinusoidal_embedding_1d(256, timestep.cpu())
    with RecordFloat64():
        out = embeddings.sinusoidal_embedding_1d(256, timestep)
    assert on_device == []
    assert out.device == timestep.device and torch.equal(out.cpu(), expected)


def test_int8_file_without_a_linear_weight(nodes):
    """ComfyUI's quantized Linear sets a missing weight to None instead of reporting it, the loader has to catch that."""
    operations = comfy.ops.mixed_precision_ops({"mixed_ops": True}, torch.bfloat16)
    module = torch.nn.Sequential(operations.Linear(4, 4), operations.Linear(4, 4))
    sd = {"0.weight": torch.zeros(4, 4, dtype=torch.bfloat16), "0.bias": torch.zeros(4, dtype=torch.bfloat16), "1.bias": torch.zeros(4, dtype=torch.bfloat16)}
    with pytest.raises(RuntimeError, match=r"missing=\['1\.weight'\]"):
        nodes._patcher(module, sd, torch.device("cpu"), torch.device("cpu"), "dit_int8.safetensors")


def test_color_correction_can_be_cancelled(nodes, monkeypatch):
    def fake_denoise(dit_patcher, lq, timeline, noise, context_kv, step, device, dtype, ram_share):
        return torch.zeros(noise.shape, dtype=dtype)

    def fake_decode(decoder, latents, lq, timeline, repeat, device, dtype):
        yield 0, torch.zeros(1, 3, 1, *lq.shape[-2:])

    corrected = []

    def cancel_in_first_frame(generated, reference):
        corrected.append(generated)
        comfy.model_management.interrupt_current_processing(True)
        return generated[0]

    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda *args, **kwargs: None)
    monkeypatch.setattr(nodes, "_denoise", fake_denoise)
    monkeypatch.setattr(nodes, "_decode", fake_decode)
    monkeypatch.setattr(nodes, "wavelet_color_correction", cancel_in_first_frame)
    pipe = {"mode": "turbo", "weights": "bf16", "dit": SimpleNamespace(model=SimpleNamespace(context_kv=lambda context: None)), "decoder": SimpleNamespace(model=None),
            "prompt": torch.zeros(1, 4096), "dtype": torch.bfloat16, "lq_dtype": torch.float16, "decoder_dtype": torch.float32}
    try:
        with pytest.raises(comfy.model_management.InterruptProcessingException):
            nodes.FlashVSRPlusUpscale.execute(pipe, torch.rand(4, 32, 32, 3), 4.0, "4", True, 1)
    finally:
        comfy.model_management.interrupt_current_processing(False)
    assert len(corrected) == 1


def test_example_workflow_is_a_template(monkeypatch):
    """ComfyUI lists and serves templates from example_workflows/, the frontend shows them under Templates."""
    package = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    name = os.path.basename(package)
    monkeypatch.setattr(folder_paths, "get_folder_paths", lambda kind: [os.path.dirname(package)])

    async def fetch():
        app, routes = web.Application(), web.RouteTableDef()
        CustomNodeManager().add_routes(routes, app, [(name, package)])
        app.add_routes(routes)
        async with test_utils.TestClient(test_utils.TestServer(app)) as client:
            listed = await (await client.get("/workflow_templates")).json()
            served = await client.get(f"/api/workflow_templates/{name}/flashvsr_plus_example_workflow.json")
            return listed, served.status, await served.read()

    listed, status, served = asyncio.run(fetch())
    assert listed.get(name) == ["flashvsr_plus_example_workflow"]
    with open(os.path.join(package, "example_workflows", "flashvsr_plus_example_workflow.json"), "rb") as f:
        assert (status, served) == (200, f.read())


def dit_16gb_card(nodes, monkeypatch, vram_free, ram_share):
    """x4 run of a 1024x576 clip on a 16 GB card: DynamicVRAM base DiT with vram_free bytes next to its weights, ram_share bytes for the K/V cache."""
    weights = 3256 << 20
    dit = torch.nn.ParameterList([dit_weights(weights)])
    dit.blocks, dit.dim = [SimpleNamespace(self_attn=SimpleNamespace(cache_windows=3)) for _ in range(30)], 1536
    dit.context_kv = lambda context: None
    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cuda"))
    monkeypatch.setattr(comfy.model_management, "get_total_memory", lambda *args, **kwargs: 16 << 30)
    monkeypatch.setattr(comfy.model_management, "extra_reserved_memory", lambda: 0)
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda *args, **kwargs: None)
    monkeypatch.setattr(nodes, "_cache_ram", lambda device: ram_share)

    def denoise(*args):
        raise Built

    monkeypatch.setattr(nodes, "_denoise", denoise)
    patcher = SimpleNamespace(model=dit, is_dynamic=lambda: True, get_free_memory=lambda device: weights + vram_free)
    pipe = {"mode": "base", "weights": "bf16", "dit": patcher, "prompt": torch.zeros(512, 8), "dtype": torch.bfloat16, "lq_dtype": torch.float16, "decoder_dtype": torch.float16}
    return lambda **kwargs: nodes.FlashVSRPlusUpscale.execute(pipe, torch.rand(1, 576, 1024, 3), 4.0, "4", False, 1, **kwargs)


def test_dit_that_does_not_fit_stops_before_it_runs(nodes, monkeypatch):
    # run 2: 38.0 GB K/V cache and 13.6 GB activations, 7.1 GB VRAM and 22.7 GB RAM share; the caches left in VRAM spilled into shared GPU memory
    run = dit_16gb_card(nodes, monkeypatch, int(7.1 * 2**30), int(22.7 * 2**30))
    with pytest.raises(comfy.model_management.OOM_EXCEPTION, match=r"needs 30\.1 GB VRAM for a 4096x2304 DiT tile .* 7\.1 GB free"):
        run()


def test_suggested_dit_tile_size_is_the_largest_that_fits(nodes, monkeypatch):
    run = dit_16gb_card(nodes, monkeypatch, int(7.1 * 2**30), int(22.7 * 2**30))
    with pytest.raises(comfy.model_management.OOM_EXCEPTION) as error:
        run()
    size = int(re.search(r"dit_tile_size <= (\d+)", str(error.value)).group(1))
    with pytest.raises(Built):
        run(dit_tiled=True, dit_tile_size=size)
    with pytest.raises(comfy.model_management.OOM_EXCEPTION):
        run(dit_tiled=True, dit_tile_size=size + 16)


def test_dit_that_fits_runs(nodes, monkeypatch):
    run = dit_16gb_card(nodes, monkeypatch, 14 << 30, 40 << 30)
    with pytest.raises(Built):
        run()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_dit_progress_follows_the_gpu(nodes, monkeypatch):
    # the bar counted queued chunks: it reached 100% while the GPU still had minutes of DiT work
    forward_stream = nodes.FlashVSRDiT.forward_stream
    computed, finished = [], []

    def slow_forward_stream(self, *args, **kwargs):
        prediction = forward_stream(self, *args, **kwargs)
        torch.cuda._sleep(100_000_000)
        computed.append(torch.cuda.Event())
        computed[-1].record()
        return prediction

    monkeypatch.setattr(nodes.FlashVSRDiT, "forward_stream", slow_forward_stream)
    denoise_tiny(nodes, monkeypatch, torch.device("cuda"), step=lambda: finished.append(computed[len(finished)].query()))
    assert finished == [True] * 4


def test_every_dit_tile_gets_the_first_tiles_ram_share(nodes, monkeypatch):
    # DynamicVRAM pins the DiT weights in RAM during the first tile; the second tile measured less free RAM, kept fewer K/V cache
    # blocks in RAM and the rest overflowed the VRAM into shared GPU memory
    run = dit_16gb_card(nodes, monkeypatch, 10 << 30, 0)
    share = {"bytes": 22 << 30}
    monkeypatch.setattr(nodes, "_cache_ram", lambda device: share["bytes"])
    placements = []

    def denoise(dit_patcher, lq, timeline, noise, *args):
        _, _, device, dtype, ram_share = args
        placements.append([cache.offload for cache in nodes._kv_caches(dit_patcher, 1, lq.shape[-2], lq.shape[-1], device, dtype, ram_share)])
        share["bytes"] = 16 << 30
        if len(placements) == 2:
            raise Built
        return torch.zeros(noise.shape)

    monkeypatch.setattr(nodes, "_denoise", denoise)
    with pytest.raises(Built):
        run(dit_tiled=True, dit_tile_size=576)
    assert sum(placements[0]) == 30
    assert placements[1] == placements[0]


def test_dit_tiles_share_the_text_kv(nodes, monkeypatch):
    computed, received = [], []

    def context_kv(context):
        computed.append(context)
        return computed

    def fake_denoise(dit_patcher, lq, timeline, noise, context_kv, step, device, dtype, ram_share):
        received.append(context_kv)
        return torch.zeros(noise.shape, dtype=dtype)

    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda *args, **kwargs: None)
    monkeypatch.setattr(nodes, "_denoise", fake_denoise)
    pipe = {"mode": "turbo", "weights": "bf16", "dit": SimpleNamespace(model=SimpleNamespace(context_kv=context_kv)), "decoder": SimpleNamespace(model=LQDecoder()),
            "prompt": torch.zeros(512, 8), "dtype": torch.bfloat16, "lq_dtype": torch.float16, "decoder_dtype": torch.float32}
    nodes.FlashVSRPlusUpscale.execute(pipe, torch.rand(1, 128, 256, 3), 1.0, "4", False, 1, dit_tiled=True)
    assert len(received) > 1
    assert [context.shape for context in computed] == [(1, 512, 8)]
    assert all(kv is computed for kv in received)


def test_progress_counts_decoded_chunks(nodes, monkeypatch):
    # the bar counted only DiT chunks: it sat at 100% for the whole decode
    decoded, progress = [], []

    class CountingDecoder(LQDecoder):
        def __call__(self, latents, cond, mem):
            decoded.append(len(progress))
            return super().__call__(latents, cond, mem)

    class RecordingBar:
        def __init__(self, total):
            self.total = total

        def update_absolute(self, value, total=None):
            assert total == self.total
            progress.append((value, total))

    def fake_denoise(dit_patcher, lq, timeline, noise, context_kv, step, device, dtype, ram_share):
        for _ in range(noise.shape[2] // nodes.CHUNK_LATENTS):
            step()
        return torch.zeros(noise.shape, dtype=dtype)

    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda *args, **kwargs: None)
    monkeypatch.setattr(comfy.utils, "ProgressBar", RecordingBar)
    monkeypatch.setattr(nodes, "_denoise", fake_denoise)
    pipe = {"mode": "turbo", "weights": "bf16", "dit": SimpleNamespace(model=SimpleNamespace(context_kv=lambda context: None)), "decoder": SimpleNamespace(model=CountingDecoder()),
            "prompt": torch.zeros(1, 4096), "dtype": torch.bfloat16, "lq_dtype": torch.float16, "decoder_dtype": torch.float32}
    # 64 px output padded to 128: the VAE tiles past the frame only cover padding and are not decoded
    nodes.FlashVSRPlusUpscale.execute(pipe, torch.rand(23, 64, 64, 3), 1.0, "4", False, 1, vae_tiled=True, vae_tile_size=32, vae_overlap=8)
    dit_steps, decode_steps = decoded[0], len(decoded)
    assert dit_steps > 0 and decode_steps > 1
    # the decode restarts the bar at 0
    assert progress == [(value, dit_steps) for value in range(1, dit_steps + 1)] + [(value, decode_steps) for value in range(1, decode_steps + 1)]
    # a chunk counts once it is decoded, not when its decode starts
    assert decoded == list(range(dit_steps, dit_steps + decode_steps))
