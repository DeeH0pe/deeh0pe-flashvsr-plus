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
from huggingface_hub import hf_hub_download

from .inference.config import INPUT_MULTIPLE, TEMPORAL_DOWNSAMPLE
from .inference.loading import ModelPaths, build_model_bundle
from .inference.postprocessing import WaveletColorCorrector
from .inference.preprocessing import expand_for_temporal_compression, merge_temporal_output, repeat_last_frame, valid_frame_count
from .inference.presets import INFERENCE_MODES, stream_config_for_mode
from .inference.runners import StreamRunner
from .models.attention import stream_block_sparse_attention

MODELS_ROOT = os.path.join(folder_paths.models_dir, "FlashVSR_Plus")
HF_REPO = "ruchangyao/FlashVSR_plus"
PACKAGE_ROOT = os.path.dirname(os.path.abspath(__file__))

FlashVSRPipe = io.Custom("FLASHVSR_PLUS_PIPE")


def _config(mode, device=None, **kwargs):
    config = stream_config_for_mode(mode, device=str(device or comfy.model_management.get_torch_device()), attn_kernel="comfy", **kwargs)
    if stream_block_sparse_attention is not None:
        # one fused launch per layer instead of the bucketed ComfyUI attention calls, 3-15x faster
        config.attn_kernel = "triton_block_sparse"
    return config


def calculate_tile_coords(height, width, tile_size, overlap):
    # the feather mask ramps over at most half a tile, a larger overlap only leaves gaps or adds tiles
    overlap = min(overlap, tile_size // 2)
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
        ramp = 0.5 - 0.5 * torch.cos(math.pi * torch.linspace(1.0 / overlap, 1.0, overlap))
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
            description="Loads FlashVSR+ from models/FlashVSR_Plus/<mode>/{dit,lq_proj_in}.safetensors and models/FlashVSR_Plus/TCDecoder.ckpt, downloading missing files from Hugging Face.",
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
        paths = _paths(mode, weights)
        for path in (paths.dit, paths.lq_projection, paths.tiny_decoder):
            if path is not None and not os.path.isfile(path):
                filename = os.path.relpath(path, MODELS_ROOT).replace(os.sep, "/")
                logging.info(f"FlashVSR+: downloading {filename} from {HF_REPO}")
                hf_hub_download(HF_REPO, filename, local_dir=MODELS_ROOT)
        bundle = build_model_bundle(_config(mode, device=offload_device), paths).eval()
        if weights == "int8":
            load_int8_dit(bundle.denoiser, os.path.join(MODELS_ROOT, mode, "dit_int8.safetensors"), torch.bfloat16, load_device)
        patchers = [comfy.model_patcher.ModelPatcher(module, load_device, offload_device) for module in (bundle.denoiser, bundle.decoder.module)]
        return io.NodeOutput({"mode": mode, "weights": weights, "bundle": bundle, "patchers": patchers})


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
                io.Boolean.Input("color_correction", default=False),
                io.Int.Input("seed", default=1, min=0, max=0xffffffffffffffff, control_after_generate=True),
                io.Boolean.Input("dit_tiled", default=False, tooltip="Run the DiT on spatial tiles of the clip and blend their latents."),
                io.Int.Input("dit_tile_size", default=128, min=32, max=2048, step=16, tooltip="DiT tile size in input pixels, rounded up to the model's 128 output pixel grid."),
                io.Int.Input("dit_overlap", default=24, min=0, max=512, step=8, tooltip="Overlap between DiT tiles in input pixels."),
                io.Boolean.Input("vae_tiled", default=False, tooltip="Decode spatial tiles of the latent and blend the images."),
                io.Int.Input("vae_tile_size", default=128, min=32, max=2048, step=16, tooltip="Decoder tile size in input pixels."),
                io.Int.Input("vae_overlap", default=24, min=0, max=512, step=8, tooltip="Overlap between decoder tiles in input pixels."),
                io.Boolean.Input("cache_text_context", default=True, tooltip="Compute the cross-attention keys/values of the fixed text prompt once per run instead of for every chunk."),
            ],
            outputs=[io.Image.Output()],
        )

    @classmethod
    def execute(cls, pipe, images, scale, temporal_compression, color_correction, seed, dit_tiled=False, dit_tile_size=128, dit_overlap=24,
                vae_tiled=False, vae_tile_size=128, vae_overlap=24, cache_text_context=True) -> io.NodeOutput:
        frames, height, width = images.shape[:3]
        out_h, out_w = round(height * scale), round(width * scale)
        config = _config(pipe["mode"], seed=seed, temporal_compression=int(temporal_compression), color_correction=color_correction)
        config.stream_cache_context = cache_text_context
        config.validate()
        bundle = pipe["bundle"]
        device = comfy.model_management.get_torch_device()

        video = images.movedim(-1, 1).float() * 2.0 - 1.0
        video = F.interpolate(video, size=(out_h, out_w), mode="bicubic", align_corners=False).clamp(-1.0, 1.0)
        video = F.pad(video, (0, -out_w % INPUT_MULTIPLE, 0, -out_h % INPUT_MULTIPLE), mode="replicate").movedim(0, 1).unsqueeze(0)
        expansion = expand_for_temporal_compression(video, config.temporal_compression, model_compression=TEMPORAL_DOWNSAMPLE)
        lq = expansion.video[:, :, :valid_frame_count(expansion.video.shape[2], TEMPORAL_DOWNSAMPLE)]
        down = config.spatial_downsample
        lat_h, lat_w = lq.shape[-2] // down, lq.shape[-1] // down

        # DiT tiles are on the 128 output pixel grid of the sparse attention windows
        dit_tiles = _latent_tiles(lat_h, lat_w, dit_tile_size * scale / down, dit_overlap * scale / down, INPUT_MULTIPLE // down) if dit_tiled else [(0, 0, lat_w, lat_h)]
        tile_h, tile_w = dit_tiles[0][3] - dit_tiles[0][1], dit_tiles[0][2] - dit_tiles[0][0]
        memory_required = _estimate_memory(tile_h * down, tile_w * down)
        comfy.model_management.load_models_gpu(pipe["patchers"], memory_required=memory_required, force_full_load=True)

        # run as many DiT tiles per pass as fit in free VRAM, small tiles leave the GPU mostly idle
        free = comfy.model_management.get_free_memory(device) - comfy.model_management.extra_reserved_memory()
        batch = max(1, min(len(dit_tiles), int((free - _estimate_memory(0, 0)) // (memory_required - _estimate_memory(0, 0)))))
        batches = [dit_tiles[i:i + batch] for i in range(0, len(dit_tiles), batch)]
        vae_tiles = _latent_tiles(lat_h, lat_w, vae_tile_size * scale / down, vae_overlap * scale / down) if vae_tiled else [(0, 0, lat_w, lat_h)]

        logging.info(f"FlashVSR+: {pipe['mode']} ({pipe['weights']}), {frames} frames {width}x{height} -> {out_w}x{out_h} (x{scale:g}), "
                     f"temporal_compression {temporal_compression}, seed {seed}, color correction {'on' if color_correction else 'off'}, "
                     f"text K/V cache {'on' if cache_text_context else 'off'}")
        logging.info(f"FlashVSR+: DiT tiling {_tiling_info(dit_tiled, dit_tiles, down, dit_overlap * scale)}" + (f", {batch} tiles per pass" if len(dit_tiles) > 1 else ""))
        logging.info(f"FlashVSR+: VAE tiling {_tiling_info(vae_tiled, vae_tiles, down, vae_overlap * scale)}")

        chunk = config.streaming.chunk_latents
        chunks = math.ceil(((lq.shape[2] - 1) // TEMPORAL_DOWNSAMPLE + 1) / chunk)
        total = chunks * len(batches)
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

        runner = StreamRunner(config, bundle)
        dtype = runner._execution_dtype()
        # one noise field for the whole frame, so overlapping tiles start from the same noise
        generator = torch.Generator(device=device).manual_seed(seed)
        noise = torch.cat([torch.randn(1, config.latent_channels, chunk, lat_h, lat_w, generator=generator, device=device, dtype=dtype).cpu() for _ in range(chunks)], dim=2)

        # ComfyUI disables cuDNN/MIOpen on AMD unless COMFYUI_ENABLE_MIOPEN is set, which leaves the
        # LQ projection and decoder Conv3d on the slow fallback (about 3.5x slower on gfx1201)
        cudnn_enabled = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = True
        try:
            latents = torch.zeros(1, config.latent_channels, noise.shape[2], lat_h, lat_w)
            weight = torch.zeros(lat_h, lat_w)
            mask = create_feather_mask(tile_h, tile_w, round(dit_overlap * scale / down) if len(dit_tiles) > 1 else 0)
            for group in batches:
                tile_lq = torch.cat([lq[..., y1 * down:y2 * down, x1 * down:x2 * down] for x1, y1, x2, y2 in group])
                tile_noise = torch.cat([noise[..., y1:y2, x1:x2] for x1, y1, x2, y2 in group])
                result = runner.run(tile_lq, bundle.context, progress=progress, step=step, noise=tile_noise, decode=False).video
                for tile, (x1, y1, x2, y2) in zip(result, group):
                    latents[..., y1:y2, x1:x2] += tile.float() * mask
                    weight[y1:y2, x1:x2] += mask
            latents = (latents / weight).to(dtype)
            del noise, result

            cond = repeat_last_frame(lq, latents.shape[2] * TEMPORAL_DOWNSAMPLE - 3)
            if len(vae_tiles) == 1:
                decoded = bundle.decoder.decode(latents, lq_video=cond).video
            else:
                decoded = None
                weight = torch.zeros(lq.shape[-2], lq.shape[-1])
                for x1, y1, x2, y2 in vae_tiles:
                    comfy.model_management.throw_exception_if_processing_interrupted()
                    tile = bundle.decoder.decode(latents[..., y1:y2, x1:x2], lq_video=cond[..., y1 * down:y2 * down, x1 * down:x2 * down]).video
                    if decoded is None:
                        decoded = torch.zeros(*tile.shape[:3], lq.shape[-2], lq.shape[-1])
                    mask = create_feather_mask(tile.shape[-2], tile.shape[-1], round(vae_overlap * scale))
                    decoded[..., y1 * down:y2 * down, x1 * down:x2 * down] += tile.float() * mask
                    weight[y1 * down:y2 * down, x1 * down:x2 * down] += mask
                decoded /= weight
        finally:
            torch.backends.cudnn.enabled = cudnn_enabled

        decoded = merge_temporal_output(decoded[:, :, :lq.shape[2]], expansion, mode=config.temporal_merge, gaussian_sigma=config.temporal_gaussian_sigma)
        decoded = decoded[:, :, :expansion.source_frames]
        if color_correction:
            decoded = WaveletColorCorrector(levels=config.color_correction.levels, chunk_size=config.color_correction.chunk_size)(decoded, video[:, :, :decoded.shape[2]])
        out = decoded[0, :, :frames, :out_h, :out_w].movedim(0, -1).float().add(1.0).mul(0.5).clamp(0.0, 1.0)
        return io.NodeOutput(out.to(comfy.model_management.intermediate_device()))


def _estimate_memory(height, width):
    # measured on gfx1201 with CK attention: ~7.5 KB per padded output pixel on top of the weights
    return height * width * 7500 + 512 * 1024 * 1024


def _tiling_info(enabled, tiles, down, overlap):
    if not enabled:
        return "off"
    x1, y1, x2, y2 = tiles[0]
    rows, cols = len({t[1] for t in tiles}), len({t[0] for t in tiles})
    if len(tiles) == 1:
        return "on, clip fits in one tile"
    return f"on, {len(tiles)} tiles ({cols}x{rows}) of {(x2 - x1) * down}x{(y2 - y1) * down} px, overlap {round(overlap)} px"


def _latent_tiles(height, width, tile, overlap, multiple=1):
    # tile and overlap in latent pixels, the tile is rounded up to a multiple of `multiple`
    tile = math.ceil(tile / multiple) * multiple
    if tile >= max(height, width):
        return [(0, 0, width, height)]
    return calculate_tile_coords(height, width, tile, round(overlap))


class FlashVSRPlusExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [FlashVSRPlusLoader, FlashVSRPlusUpscale]


async def comfy_entrypoint() -> FlashVSRPlusExtension:
    return FlashVSRPlusExtension()
