import logging
import math
import os

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.utils
import folder_paths
from comfy_api.latest import ComfyExtension, io

from .inference.config import INPUT_MULTIPLE, TEMPORAL_DOWNSAMPLE
from .inference.loading import ModelPaths, build_model_bundle
from .inference.pipeline import FlashVSRInferencePipeline
from .inference.preprocessing.padding import target_frame_count
from .inference.presets import INFERENCE_MODES, stream_config_for_mode
from .inference.request import InferenceRequest

MODELS_ROOT = os.path.join(folder_paths.models_dir, "FlashVSR_Plus")
PACKAGE_ROOT = os.path.dirname(os.path.abspath(__file__))

FlashVSRPipe = io.Custom("FLASHVSR_PLUS_PIPE")


def _config(mode, device=None, **kwargs):
    return stream_config_for_mode(mode, device=str(device or comfy.model_management.get_torch_device()), attn_kernel="comfy", **kwargs)


def calculate_tile_coords(height, width, tile_size, overlap):
    stride = max(1, tile_size - overlap)
    rows = max(1, math.ceil((height - overlap) / stride))
    cols = max(1, math.ceil((width - overlap) / stride))
    coords = []
    for r in range(rows):
        for c in range(cols):
            y2, x2 = min(r * stride + tile_size, height), min(c * stride + tile_size, width)
            coords.append((max(0, x2 - tile_size), max(0, y2 - tile_size), x2, y2))
    return coords


def create_feather_mask(height, width, overlap):
    overlap = max(0, min(int(overlap), height // 2, width // 2))
    mask = torch.ones(height, width)
    if overlap > 0:
        # starts above 0 so every pixel keeps some weight
        ramp = torch.linspace(1.0 / overlap, 1.0, overlap)
        mask[:, :overlap] = torch.minimum(mask[:, :overlap], ramp)
        mask[:, -overlap:] = torch.minimum(mask[:, -overlap:], ramp.flip(0))
        mask[:overlap] = torch.minimum(mask[:overlap], ramp[:, None])
        mask[-overlap:] = torch.minimum(mask[-overlap:], ramp.flip(0)[:, None])
    return mask


def load_int8_dit(dit, path, compute_dtype, device):
    """Swap the int8 Linear layers of the checkpoint for ComfyUI mixed precision ops, load the rest as is."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} is missing, create it with: python custom_nodes/FlashVSR_Plus/convert_int8.py {os.path.basename(os.path.dirname(path))}")
    sd, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
    sd, _ = comfy.utils.convert_old_quants(sd, "", metadata)
    layer_names = sorted(k[:-len(".comfy_quant")] for k in sd if k.endswith(".comfy_quant"))
    if not layer_names:
        raise RuntimeError(f"No quantized layers found in {path}, create it with convert_int8.py")
    layers = {}
    for name in layer_names:
        prefix = name + "."
        layers[name] = {k[len(prefix):]: sd.pop(k) for k in [k for k in sd if k.startswith(prefix)]}
    missing, unexpected = dit.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.startswith("LQ_proj_in.") and k.rpartition(".")[0] not in layers]
    if missing or unexpected:
        raise RuntimeError(f"{os.path.basename(path)} does not match the FlashVSR+ DiT: missing={missing[:5]}, unexpected={unexpected[:5]}")
    ops = comfy.ops.mixed_precision_ops({"mixed_ops": True}, compute_dtype, disabled=comfy.ops.get_disabled_quant_formats(device))
    for name, layer_sd in layers.items():
        old = dit.get_submodule(name)
        new = ops.Linear(old.in_features, old.out_features, bias=old.bias is not None)
        result = new.load_state_dict(layer_sd, strict=False)
        if result.missing_keys or result.unexpected_keys:
            raise RuntimeError(f"Loading {name} failed: missing={result.missing_keys}, unexpected={result.unexpected_keys}")
        parent, _, child = name.rpartition(".")
        setattr(dit.get_submodule(parent) if parent else dit, child, new)
    dit.to(dtype=compute_dtype)


def _paths(mode, weights):
    # mode and weights come from fixed option lists, the file names are fixed
    return ModelPaths(
        dit=os.path.join(MODELS_ROOT, mode, "dit.safetensors") if weights == "bf16" else None,
        lq_projection=os.path.join(MODELS_ROOT, mode, "lq_proj_in.safetensors"),
        context=os.path.join(PACKAGE_ROOT, "prompt_tensor", "posi_prompt.pth"),
        tiny_decoder=os.path.join(MODELS_ROOT, "TCDecoder.ckpt"),
    )


class FlashVSRPlusLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FlashVSRPlusLoader",
            display_name="FlashVSR+ Loader",
            category="FlashVSR+",
            description="Loads FlashVSR+ from models/FlashVSR_Plus/<mode>/{dit,lq_proj_in}.safetensors and models/FlashVSR_Plus/TCDecoder.ckpt.",
            inputs=[
                io.Combo.Input("mode", options=list(INFERENCE_MODES), default="turbo"),
                io.Combo.Input("weights", options=["bf16", "int8"], default="bf16", tooltip="int8 uses models/FlashVSR_Plus/<mode>/dit_int8.safetensors (create it with convert_int8.py), about 1.4 GB less VRAM."),
            ],
            outputs=[FlashVSRPipe.Output(display_name="pipe")],
        )

    @classmethod
    def execute(cls, mode, weights="bf16") -> io.NodeOutput:
        if mode not in INFERENCE_MODES or weights not in ("bf16", "int8"):
            raise ValueError(f"Unknown FlashVSR+ mode {mode!r} or weights {weights!r}")
        load_device = comfy.model_management.get_torch_device()
        offload_device = comfy.model_management.unet_offload_device()
        bundle = build_model_bundle(_config(mode, device=offload_device), _paths(mode, weights)).eval()
        if weights == "int8":
            load_int8_dit(bundle.denoiser, os.path.join(MODELS_ROOT, mode, "dit_int8.safetensors"), torch.bfloat16, load_device)
        patchers = [comfy.model_patcher.ModelPatcher(module, load_device, offload_device) for module in (bundle.denoiser, bundle.decoder.module)]
        return io.NodeOutput({"mode": mode, "bundle": bundle, "patchers": patchers})


class FlashVSRPlusUpscale(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FlashVSRPlusUpscale",
            display_name="FlashVSR+ Upscale",
            category="FlashVSR+",
            inputs=[
                FlashVSRPipe.Input("pipe"),
                io.Image.Input("images"),
                io.Float.Input("scale", default=4.0, min=1.0, max=8.0, step=0.5),
                io.Combo.Input("temporal_compression", options=["1", "2", "4"], default="4", tooltip="Lower to 2 or 1 for videos with large motion."),
                io.Int.Input("decode_every", default=0, min=0, max=1024, step=4, tooltip="0 decodes the whole video at once, a multiple of 4 decodes in segments to save memory."),
                io.Boolean.Input("color_correction", default=False),
                io.Int.Input("seed", default=1, min=0, max=0xffffffffffffffff),
                io.Int.Input("tile_size", default=0, min=0, max=2048, step=16, tooltip="Tile size in input pixels, 0 processes the whole frame at once. Each tile runs the whole clip."),
                io.Int.Input("tile_overlap", default=24, min=0, max=512, step=8, tooltip="Overlap between tiles in input pixels, blended with a feather mask."),
                io.Boolean.Input("cache_text_context", default=True, tooltip="Compute the cross-attention keys/values of the fixed text prompt once per run instead of for every chunk."),
            ],
            outputs=[io.Image.Output()],
        )

    @classmethod
    def execute(cls, pipe, images, scale, temporal_compression, decode_every, color_correction, seed, tile_size=0, tile_overlap=24, cache_text_context=True) -> io.NodeOutput:
        frames, height, width = images.shape[:3]
        out_h, out_w = round(height * scale), round(width * scale)
        compression = int(temporal_compression)
        config = _config(
            pipe["mode"],
            seed=seed,
            decode_every=decode_every or "auto",
            temporal_compression=compression,
            color_correction=color_correction,
        )
        config.stream_cache_context = cache_text_context
        bundle = pipe["bundle"]
        tiles = calculate_tile_coords(height, width, tile_size, tile_overlap) if 0 < tile_size < max(height, width) else [(0, 0, width, height)]

        tile_h = round(min(height, tile_size or height) * scale)
        tile_w = round(min(width, tile_size or width) * scale)
        memory_required = _estimate_memory(tile_h + -tile_h % INPUT_MULTIPLE, tile_w + -tile_w % INPUT_MULTIPLE)
        comfy.model_management.load_models_gpu(pipe["patchers"], memory_required=memory_required, force_full_load=True)

        # run as many equally sized tiles per pass as fit in free VRAM, small tiles leave the GPU mostly idle
        device = comfy.model_management.get_torch_device()
        free = comfy.model_management.get_free_memory(device) - comfy.model_management.extra_reserved_memory()
        batch = max(1, min(len(tiles), int((free - _estimate_memory(0, 0)) // (memory_required - _estimate_memory(0, 0)))))
        groups = {}
        for x1, y1, x2, y2 in tiles:
            out_tile = (round(x1 * scale), round(y1 * scale), round(x2 * scale), round(y2 * scale))
            groups.setdefault((out_tile[3] - out_tile[1], out_tile[2] - out_tile[0]), []).append(((x1, y1, x2, y2), out_tile))
        batches = [group[i:i + batch] for group in groups.values() for i in range(0, len(group), batch)]

        # same chunk count as StreamRunner: frames on the model's temporal grid, 4 latents per chunk
        expanded = 1 + (target_frame_count(frames, compression) - 1) * (TEMPORAL_DOWNSAMPLE // compression)
        latents = (expanded - 1) // TEMPORAL_DOWNSAMPLE + 1
        total = math.ceil(latents / config.streaming.chunk_latents) * len(batches)
        pbar = comfy.utils.ProgressBar(total)
        done = 0

        def progress(message):
            comfy.model_management.throw_exception_if_processing_interrupted()
            logging.debug(f"FlashVSR+: {message}")

        def step():
            nonlocal done
            comfy.model_management.throw_exception_if_processing_interrupted()
            done += 1
            pbar.update_absolute(done, total)
            filled = 20 * done // total
            print(f"\rFlashVSR+ DiT: {done}/{total} |{'#' * filled}{'-' * (20 - filled)}| {100 * done / total:.1f}%", end="" if done < total else "\n", flush=True)

        pipeline = FlashVSRInferencePipeline(config, bundle)
        # ComfyUI disables cuDNN/MIOpen on AMD unless COMFYUI_ENABLE_MIOPEN is set, which leaves the
        # LQ projection and decoder Conv3d on the slow fallback (about 3.5x slower on gfx1201)
        cudnn_enabled = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = True
        try:
            if len(tiles) == 1:
                out = _upscale(pipeline, bundle, images[None], out_h, out_w, progress, step)[0]
            else:
                out = torch.zeros(frames, out_h, out_w, 3)
                weight = torch.zeros(out_h, out_w, 1)
                for group in batches:
                    tile_out_h, tile_out_w = group[0][1][3] - group[0][1][1], group[0][1][2] - group[0][1][0]
                    upscaled = _upscale(pipeline, bundle, torch.stack([images[:, y1:y2, x1:x2] for (x1, y1, x2, y2), _ in group]), tile_out_h, tile_out_w, progress, step)
                    mask = create_feather_mask(tile_out_h, tile_out_w, round(tile_overlap * scale))[..., None]
                    for tile, (_, (ox1, oy1, ox2, oy2)) in zip(upscaled, group):
                        out[:, oy1:oy2, ox1:ox2] += tile * mask
                        weight[oy1:oy2, ox1:ox2] += mask
                out /= weight
        finally:
            torch.backends.cudnn.enabled = cudnn_enabled
        return io.NodeOutput(out.to(comfy.model_management.intermediate_device()))


def _estimate_memory(height, width):
    # measured on gfx1201 with CK attention: ~7.5 KB per padded output pixel on top of the weights
    return height * width * 7500 + 512 * 1024 * 1024


def _upscale(pipeline, bundle, images, out_h, out_w, progress, step):
    # [tiles, F, H, W, 3] -> [tiles, F, out_h, out_w, 3], all tiles run as one batch
    tiles, frames = images.shape[:2]
    pad_h, pad_w = -out_h % INPUT_MULTIPLE, -out_w % INPUT_MULTIPLE
    video = images.flatten(0, 1).movedim(-1, 1).float() * 2.0 - 1.0
    video = F.interpolate(video, size=(out_h, out_w), mode="bicubic", align_corners=False).clamp(-1.0, 1.0)
    video = F.pad(video, (0, pad_w, 0, pad_h), mode="replicate")
    video = video.unflatten(0, (tiles, frames)).movedim(1, 2)
    result = pipeline.infer(InferenceRequest(lq_video=video, context=bundle.context), progress=progress, step=step)
    out = result.video[:, :, :frames, :out_h, :out_w].movedim(1, -1)
    return out.float().add(1.0).mul(0.5).clamp(0.0, 1.0).cpu()


class FlashVSRPlusExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [FlashVSRPlusLoader, FlashVSRPlusUpscale]


async def comfy_entrypoint() -> FlashVSRPlusExtension:
    return FlashVSRPlusExtension()
