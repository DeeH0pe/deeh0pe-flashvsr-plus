import logging
import math
import os

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.model_patcher
import comfy.model_prefetch
import comfy.ops
import comfy.system_memory
import comfy.utils
import folder_paths
from comfy.quant_ops import QuantizedTensor
from comfy_api.latest import ComfyExtension, io
from huggingface_hub import hf_hub_download

from .models.attention import stream_block_sparse_attention
from .models.decoder import TinyDecoder
from .models.dit import FlashVSRDiT
from .models.kv_cache import BlockKVCache
from .video import merge_frames, wavelet_color_correction

MODELS_ROOT = os.path.join(folder_paths.models_dir, "FlashVSR_Plus")
HF_REPO = "ruchangyao/FlashVSR_plus"
PACKAGE_ROOT = os.path.dirname(os.path.abspath(__file__))
MODES = ("turbo", "base")
IMPLEMENTATIONS = ("auto", "own", "comfy")

# output pixels are padded to the 128 px grid of the (2,8,8) sparse attention windows
INPUT_MULTIPLE = 128
SPATIAL_DOWNSAMPLE = 8
TEMPORAL_DOWNSAMPLE = 4
LATENT_CHANNELS = 16
# latent pixels of the padding that are decoded next to the output for its decoder context: 69 dB against the whole padding
DECODE_MARGIN = 2
# latent frames per stream chunk
CHUNK_LATENTS = 4
CHUNK_FRAMES = CHUNK_LATENTS * TEMPORAL_DOWNSAMPLE
# the K/V cache may fill the system RAM up to this share, counting everything that is running
CACHE_RAM_LIMIT = 0.6
# temporal windows in the K/V cache, all 30 blocks
CACHE_WINDOWS = {"turbo": 5 * 3 + 25, "base": 30 * 3}

FlashVSRPipe = io.Custom("FLASHVSR_PLUS_PIPE")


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


def _feather_ramp(size, overlap):
    # capped at half of this axis only: a clip thinner than one tile is still tiled along the other axis
    overlap = max(0, min(int(overlap), size // 2))
    edge = torch.ones(size)
    if overlap > 0:
        # starts above 0 so every pixel keeps some weight
        ramp = 0.5 - 0.5 * torch.cos(math.pi * torch.linspace(1.0 / overlap, 1.0, overlap))
        edge[:overlap] = ramp
        edge[-overlap:] = ramp.flip(0)
    return edge


def create_feather_mask(height, width, overlap):
    # a product, so a ramp at a frame edge without a neighbor tile cancels out when the weights are normalized
    return _feather_ramp(height, overlap)[:, None] * _feather_ramp(width, overlap)


def _load_state_dict(path, int8):
    if not int8:
        return comfy.utils.load_torch_file(path)
    if not os.path.isfile(path):
        mode = os.path.basename(os.path.dirname(path))
        raise FileNotFoundError(f"{path} is missing: load {mode} with bf16 weights once to download dit.safetensors, then run: python \"{os.path.join(PACKAGE_ROOT, 'convert_int8.py')}\" {mode} \"{os.path.dirname(os.path.dirname(path))}\"")
    sd, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
    sd, _ = comfy.utils.convert_old_quants(sd, "", metadata)
    if not any(k.endswith(".comfy_quant") for k in sd):
        raise RuntimeError(f"No quantized layers found in {path}, create it with convert_int8.py")
    return sd


def _patcher(module, sd, load_device, offload_device, name):
    comfy.model_management.archive_model_dtypes(module)
    patcher = comfy.model_patcher.CoreModelPatcher(module, load_device=load_device, offload_device=offload_device)
    missing, unexpected = module.load_state_dict(sd, strict=False, assign=patcher.is_dynamic())
    # quantized Linears set a missing weight to None instead of reporting it
    missing += [f"{key}.weight" for key, m in module.named_modules() if isinstance(m, comfy.ops.MixedPrecisionOp) and m.weight is None]
    if missing or unexpected:
        raise RuntimeError(f"{name} does not match FlashVSR+: missing={missing[:5]}, unexpected={unexpected[:5]}")
    return patcher


class FlashVSRPlusLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FlashVSRPlusLoader",
            display_name="FlashVSR+ Loader",
            category="FlashVSR+",
            description="Loads FlashVSR+ from models/FlashVSR_Plus/<mode>/{dit,lq_proj_in}.safetensors and models/FlashVSR_Plus/TCDecoder.ckpt, downloading missing files from Hugging Face.",
            inputs=[
                io.Combo.Input("mode", options=list(MODES), default="turbo"),
                io.Combo.Input("weights", options=["bf16", "int8"], default="bf16", tooltip="int8 uses models/FlashVSR_Plus/<mode>/dit_int8.safetensors (create it with convert_int8.py), about 1.4 GB less VRAM."),
                io.Combo.Input("implementation", options=list(IMPLEMENTATIONS), default="auto", optional=True,
                               tooltip="own: Triton kernels for the sparse attention and the decoder. comfy: ComfyUI attention and plain decoder ops, several times slower. auto: own if Triton and a CUDA or ROCm GPU are available."),
            ],
            outputs=[FlashVSRPipe.Output(display_name="pipe")],
        )

    @classmethod
    def execute(cls, mode, weights="bf16", implementation="auto") -> io.NodeOutput:
        if mode not in MODES or weights not in ("bf16", "int8") or implementation not in IMPLEMENTATIONS:
            raise ValueError(f"Unknown FlashVSR+ mode {mode!r}, weights {weights!r} or implementation {implementation!r}")
        load_device = comfy.model_management.get_torch_device()
        gpu = comfy.model_management.is_device_cuda(load_device)
        if implementation == "own" and (stream_block_sparse_attention is None or not gpu):
            raise RuntimeError("FlashVSR+ implementation 'own' needs Triton and a CUDA or ROCm GPU")
        use_triton = implementation != "comfy" and stream_block_sparse_attention is not None and gpu
        offload_device = comfy.model_management.unet_offload_device()
        dtype = torch.bfloat16
        int8 = weights == "int8"
        # mode and weights come from fixed option lists, the file names are fixed
        dit_path = os.path.join(MODELS_ROOT, mode, "dit_int8.safetensors" if int8 else "dit.safetensors")
        lq_path = os.path.join(MODELS_ROOT, mode, "lq_proj_in.safetensors")
        decoder_path = os.path.join(MODELS_ROOT, "TCDecoder.ckpt")
        for path in ((lq_path, decoder_path) if int8 else (dit_path, lq_path, decoder_path)):
            if not os.path.isfile(path):
                filename = os.path.relpath(path, MODELS_ROOT).replace(os.sep, "/")
                logging.info(f"FlashVSR+: downloading {filename} from {HF_REPO}")
                hf_hub_download(HF_REPO, filename, local_dir=MODELS_ROOT)

        if int8:
            operations = comfy.ops.mixed_precision_ops({"mixed_ops": True}, dtype, disabled=comfy.ops.get_disabled_quant_formats(load_device))
        else:
            operations = comfy.ops.pick_operations(dtype, dtype, load_device=load_device)
        # fp16 keeps 3 more bits of the LQ frames than bf16, and MIOpen has Winograd convolutions for it but not for bf16
        lq_dtype = torch.float16 if comfy.model_management.should_use_fp16(load_device) else dtype
        dit = FlashVSRDiT(mode == "turbo", use_triton, dtype=dtype, lq_dtype=lq_dtype, operations=operations)
        sd = _load_state_dict(dit_path, int8)
        if not int8:
            # the checkpoints are float32, DynamicVRAM would keep them that way in RAM and VRAM
            sd = {k: v.to(dtype) for k, v in sd.items()}
        sd.update({"LQ_proj_in." + k: v.to(lq_dtype) for k, v in comfy.utils.load_torch_file(lq_path).items()})
        dit_patcher = _patcher(dit, sd, load_device, offload_device, os.path.basename(dit_path))
        del sd

        # MIOpen has Winograd convolutions for fp16 but not for bf16
        decoder_dtype = comfy.model_management.vae_dtype(load_device, [torch.float16, torch.bfloat16])
        decoder = TinyDecoder(use_triton).to(decoder_dtype)
        decoder_sd = {k: v.to(decoder_dtype) for k, v in comfy.utils.load_torch_file(decoder_path).items()}
        decoder_patcher = _patcher(decoder, decoder_sd, load_device, comfy.model_management.vae_offload_device(), "TCDecoder.ckpt")

        prompt = torch.load(os.path.join(PACKAGE_ROOT, "prompt_tensor", "posi_prompt.pth"), map_location="cpu", weights_only=True).squeeze(0)
        logging.info(f"FlashVSR+: {mode} ({weights}), {'Triton' if use_triton else 'ComfyUI'} sparse attention")
        return io.NodeOutput({"mode": mode, "weights": weights, "dit": dit_patcher, "decoder": decoder_patcher, "prompt": prompt, "dtype": dtype, "lq_dtype": lq_dtype, "decoder_dtype": decoder_dtype})


def _downscale(images, factor):
    """IMAGE frames area averaged to factor times their size, frame by frame so the RAM only grows by the small clip."""
    # round() first: 720 * 0.7 is 503.99999999999994
    height, width = (max(1, int(round(size * factor, 6))) for size in images.shape[1:3])
    out = torch.empty(images.shape[0], height, width, 3, dtype=images.dtype, device=images.device)
    for i in range(images.shape[0]):
        out[i] = F.interpolate(images[i:i + 1, ..., :3].movedim(-1, 1), size=(height, width), mode="area")[0].movedim(0, -1)
    return out


def _upscale(images, out_h, out_w, pad_h, pad_w):
    """IMAGE frames -> [1,3,F,H,W] float32 in [-1, 1], bicubic upscaled and replicate padded."""
    video = images[..., :3].movedim(-1, 1).float() * 2.0 - 1.0
    video = F.interpolate(video, size=(out_h, out_w), mode="bicubic", align_corners=False).clamp_(-1.0, 1.0)
    return F.pad(video, (0, pad_w, 0, pad_h), mode="replicate").movedim(0, 1).unsqueeze(0)


class _LQFrames:
    """The upscaled clip [1,3,F,H,W] or a crop of it. Frames are upscaled on the device when a chunk needs them, so the clip is not kept in RAM."""

    def __init__(self, images, size, device, dtype, region=(slice(None), slice(None))):
        self.images, self.size, self.device, self.dtype, self.region = images, size, device, dtype, region
        h, w = size[0] + size[2], size[1] + size[3]
        self.shape = (1, 3, images.shape[0], len(range(h)[region[0]]), len(range(w)[region[1]]))

    def crop(self, rows, cols):
        return _LQFrames(self.images, self.size, self.device, self.dtype, (rows, cols))

    def gather(self, indices):
        frames = {}
        for i in indices:
            if i not in frames:
                frames[i] = _upscale(self.images[i:i + 1].to(self.device, non_blocking=comfy.model_management.device_supports_non_blocking(self.device)), *self.size)[..., self.region[0], self.region[1]].to(self.dtype, copy=True)
        return torch.cat([frames[i] for i in indices], dim=2)


def _cache_memory(temporal_windows, height, width, dim, dtype):
    # K and V of 2 latent frames per temporal window, one token per 16x16 output pixels
    return temporal_windows * 4 * (height // 16) * (width // 16) * dim * dtype.itemsize


def _cache_ram(device):
    """RAM the K/V cache may use."""
    if comfy.model_management.is_device_cpu(device) or comfy.model_management.is_device_mps(device):
        return 0
    return max(0, comfy.system_memory.virtual_memory_available() - comfy.system_memory.virtual_memory_total() * (1 - CACHE_RAM_LIMIT))


def _weight_memory(dit, dtype):
    """VRAM of the DiT weights in the compute dtype, quantized weights in their stored size."""
    return sum(p.nbytes if isinstance(p, QuantizedTensor) else p.numel() * dtype.itemsize for p in dit.parameters())


def _kv_placement(dit_patcher, batch, height, width, device, dtype, ram_share):
    """Which block caches are kept in RAM, as many as ram_share bytes allow if they do not all fit in VRAM. Also returns the VRAM the DiT then needs and the VRAM it has."""
    dit = dit_patcher.model
    sizes = [batch * _cache_memory(block.self_attn.cache_windows, height, width, dit.dim, dtype) for block in dit.blocks]
    free = dit_patcher.get_free_memory(device) - comfy.model_management.extra_reserved_memory()
    if dit_patcher.is_dynamic():
        # the free memory includes the space of the DiT weights, loaded or not
        free -= _weight_memory(dit, dtype)
    activations = batch * _dit_memory(height, width)
    ram = 0 if activations + sum(sizes) <= free else ram_share
    in_ram = []
    for size in sizes:
        in_ram.append(size <= ram)
        if in_ram[-1]:
            ram -= size
    return in_ram, activations + sum(size for size, offload in zip(sizes, in_ram) if not offload), free


def _kv_caches(dit_patcher, batch, height, width, device, dtype, ram_share):
    return [BlockKVCache(offload) for offload in _kv_placement(dit_patcher, batch, height, width, device, dtype, ram_share)[0]]


def _async_copies(device):
    return comfy.model_management.is_device_cuda(device) and comfy.model_management.device_supports_non_blocking(device)


def _pin(tensor):
    """Pins tensor only if it fits in ComfyUI's free pin budget, so no model pins are evicted for it."""
    if comfy.model_management.TOTAL_PINNED_MEMORY + tensor.nbytes > comfy.model_management.MAX_PINNED_MEMORY:
        return False
    return comfy.model_management.pin_memory(tensor, evict_active=False)


def _denoise(dit_patcher, lq, timeline, noise, prompt, cache_text_context, step, device, dtype, ram_share, context_kv=None):
    """One-step stream denoise of one LQ tile, returns the latents on the CPU.
    timeline maps every model frame to its frame in lq, ram_share is the RAM its K/V caches may take.
    context_kv is the text K/V the tiles of a run share, None computes it here."""
    dit = dit_patcher.model
    batch = lq.shape[0]
    chunks = noise.shape[2] // CHUNK_LATENTS
    # top-k draft blocks per (2,8,8) window grid, as in FlashVSR 1.1
    windows = (lq.shape[-2] // INPUT_MULTIPLE) * (lq.shape[-1] // INPUT_MULTIPLE)
    topk = int(windows * windows * 2.5) - 1
    timestep = torch.full((batch,), 1000, device=device, dtype=dtype)
    context = prompt.to(device, dtype).expand(batch, -1, -1)
    if cache_text_context and context_kv is None:
        context_kv = dit.context_kv(context)
    lq_state = [None, None]
    dit.LQ_proj_in.stream_forward(lq.gather(timeline[:1]), lq_state)
    caches = _kv_caches(dit_patcher, batch, lq.shape[-2], lq.shape[-1], device, dtype, ram_share)
    # noise and outputs chunk by chunk in pinned buffers: the copies run while the GPU works and the VRAM does not grow with the clip
    noise = noise.unflatten(2, (chunks, CHUNK_LATENTS)).movedim(2, 0).contiguous()
    out = torch.empty(noise.shape, dtype=dtype)
    pinned = [tensor for tensor in (noise, out) if _pin(tensor)] if _async_copies(device) else []
    non_blocking = len(pinned) == 2
    gpu = comfy.model_management.is_device_cuda(device)
    finished = None
    try:
        for i in range(chunks):
            conditions = dit.LQ_proj_in.stream_forward(lq.gather(timeline[1 + i * CHUNK_FRAMES:1 + (i + 1) * CHUNK_FRAMES]), lq_state)
            x = noise[i].to(device, dtype, non_blocking=non_blocking)
            prediction = dit.forward_stream(x, timestep, context_kv if cache_text_context else dit.context_kv(context), conditions, i, caches, topk,
                                            write_cache=i < chunks - 1, prefetch=dit_patcher.is_dynamic())
            out[i].copy_(x - prediction, non_blocking=non_blocking)
            if not gpu:
                step()
                continue
            # a step counts once the GPU has finished its chunk, the next chunk is queued first so the GPU does not wait
            if finished is not None:
                finished.synchronize()
                step()
            finished = torch.cuda.Event()
            finished.record()
        if finished is not None:
            finished.synchronize()
            step()
    finally:
        # an interrupted chunk can still be copying to the pinned buffers
        comfy.model_management.synchronize()
        for cache in caches:
            cache.release()
        for tensor in pinned:
            comfy.model_management.unpin_memory(tensor)
    return out.movedim(0, 2).flatten(2, 3)


def _decode(decoder, latents, lq, timeline, repeat, device, dtype):
    """Decode in 4-latent chunks that share the decoder's temporal memory, yields the first output frame index and the output frames of each chunk, about [0, 1].
    Output frame f > 0 merges the repeated model frames 1 + (f - 1) * repeat ... f * repeat, chunks never split such a group."""
    mem = [None] * len(decoder.decoder)
    for start in range(0, latents.shape[2], CHUNK_LATENTS):
        stop = min(start + CHUNK_LATENTS, latents.shape[2])
        # the first latent covers 1 LQ frame, every later one 4
        frame_start = 0 if start == 0 else start * TEMPORAL_DOWNSAMPLE - 3
        frame_stop = stop * TEMPORAL_DOWNSAMPLE - 3
        comfy.model_management.throw_exception_if_processing_interrupted()
        out = decoder(latents[:, :, start:stop].to(device, dtype), lq.gather(timeline[frame_start:frame_stop]).to(dtype), mem)
        out = out.float()
        if start == 0:
            out = torch.cat([out[:, :, :1], merge_frames(out[:, :, 1:], repeat)], dim=2)
        else:
            out = merge_frames(out, repeat)
        yield math.ceil(frame_start / repeat), out
        # free the chunk before the next one is decoded
        del out


def _dit_memory(height, width):
    # measured on gfx1201 without the K/V cache, fixed part of the LQ projection and bytes per padded output pixel of one tile
    return (450 << 20) + height * width * 1500


def _decoder_memory(height, width, dtype):
    # measured on gfx1201, bytes per output pixel of one serial decoder tile
    return height * width * {torch.float16: 2200, torch.bfloat16: 3300, torch.float32: 4300}[dtype]


def _frame_memory(height, width):
    # measured on gfx1201, bytes per output pixel of the upscale and color correction of one frame
    return height * width * 180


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
                io.Float.Input("resize_factor", default=1.0, min=0.1, max=1.0, step=0.1, optional=True,
                               tooltip="Downscale the input frames (area) before upscaling, e.g. 0.5 for 1080p videos to save VRAM. scale and the tile sizes apply to the downscaled frames."),
            ],
            outputs=[io.Image.Output()],
        )

    @classmethod
    def execute(cls, pipe, images, scale, temporal_compression, color_correction, seed, dit_tiled=False, dit_tile_size=128, dit_overlap=24,
                vae_tiled=False, vae_tile_size=128, vae_overlap=24, cache_text_context=True, resize_factor=1.0) -> io.NodeOutput:
        if images.shape[0] == 0:
            raise ValueError("FlashVSR+ needs at least one input frame")
        downscale_info = "off"
        if resize_factor < 1.0:
            input_size = f"{images.shape[2]}x{images.shape[1]}"
            images = _downscale(images, resize_factor)
            downscale_info = f"x{resize_factor:g} (area), {input_size} -> {images.shape[2]}x{images.shape[1]}"
        frames, height, width = images.shape[:3]
        out_h, out_w = round(height * scale), round(width * scale)
        # rounded up to even, video encoders such as libx264 (yuv420) fail on odd sizes
        out_h, out_w = out_h + out_h % 2, out_w + out_w % 2
        device = comfy.model_management.get_torch_device()
        dtype, lq_dtype, decoder_dtype = pipe["dtype"], pipe["lq_dtype"], pipe["decoder_dtype"]
        down = SPATIAL_DOWNSAMPLE

        pad_h, pad_w = -out_h % INPUT_MULTIPLE, -out_w % INPUT_MULTIPLE
        compression = int(temporal_compression)
        repeat = TEMPORAL_DOWNSAMPLE // compression
        # the timeline is padded to compression * n + 1 frames, then every later frame is repeated onto the model's 4x grid
        lq_frames = 1 + -(-(frames - 1) // compression) * compression * repeat
        lat_h, lat_w = (out_h + pad_h) // down, (out_w + pad_w) // down

        # overlaps in latent pixels, the tiles and their feather masks use the same value
        dit_overlap, vae_overlap = round(dit_overlap * scale / down), round(vae_overlap * scale / down)
        # DiT tiles are on the 128 output pixel grid of the sparse attention windows
        dit_tiles = _latent_tiles(lat_h, lat_w, dit_tile_size * scale / down, dit_overlap, INPUT_MULTIPLE // down) if dit_tiled else [(0, 0, lat_w, lat_h)]
        tile_h, tile_w = dit_tiles[0][3] - dit_tiles[0][1], dit_tiles[0][2] - dit_tiles[0][0]
        dit_memory = _dit_memory(tile_h * down, tile_w * down)
        cache_memory = _cache_memory(CACHE_WINDOWS[pipe["mode"]], tile_h * down, tile_w * down, 1536, dtype)
        cache_ram = _cache_ram(device)
        # the DiT weights are only offloaded for the part of the cache that does not fit in RAM
        min_cache_memory = max(0, cache_memory - cache_ram)
        if cache_ram > 0 and _weight_memory(pipe["dit"].model, dtype) + dit_memory + cache_memory > comfy.model_management.get_total_memory(device) - comfy.model_management.extra_reserved_memory():
            cache_memory = min_cache_memory
        frame_memory = _frame_memory(lat_h * down, lat_w * down)
        with comfy.model_prefetch.pause_malloc_graph():
            comfy.model_management.load_models_gpu([pipe["dit"]], memory_required=max(dit_memory + cache_memory, frame_memory),
                                                   minimum_memory_required=max(dit_memory + min_cache_memory, frame_memory))
        # one share for all tiles: DynamicVRAM pins the DiT weights in RAM during the first tile and keeps them, the next tiles would get less
        ram_share = _cache_ram(device)
        # an overflowing VRAM does not fail on Windows, it spills into shared GPU memory until the RAM is full
        if not (comfy.model_management.is_device_cpu(device) or comfy.model_management.is_device_mps(device)):
            needed, free = _kv_placement(pipe["dit"], 1, tile_h * down, tile_w * down, device, dtype, ram_share)[1:]
            if needed > free:
                message = f"FlashVSR+ DiT needs {needed / 2**30:.1f} GB VRAM for a {tile_w * down}x{tile_h * down} DiT tile with its K/V cache, {free / 2**30:.1f} GB free."
                # DiT tiles are squares on the 128 output pixel grid, cut to the frame
                for tile in range(max(tile_h, tile_w) * down - INPUT_MULTIPLE, 0, -INPUT_MULTIPLE):
                    size = int(tile / scale) // 16 * 16
                    if size >= 32 and _kv_placement(pipe["dit"], 1, min(tile, lat_h * down), min(tile, lat_w * down), device, dtype, ram_share)[1] <= free:
                        message += f" Enable dit_tiled with dit_tile_size <= {size}."
                        break
                raise comfy.model_management.OOM_EXCEPTION(message)
        lq = _LQFrames(images, (out_h, out_w, pad_h, pad_w), device, lq_dtype)
        # the DiT needs the whole 128 px grid, the decoder only the output and a margin
        dec_h, dec_w = min(lat_h, math.ceil(out_h / down) + DECODE_MARGIN), min(lat_w, math.ceil(out_w / down) + DECODE_MARGIN)
        vae_tiles = _latent_tiles(dec_h, dec_w, vae_tile_size * scale / down, vae_overlap) if vae_tiled else [(0, 0, dec_w, dec_h)]

        logging.info(f"FlashVSR+: {pipe['mode']} ({pipe['weights']}), {frames} frames {width}x{height} -> {out_w}x{out_h} (x{scale:g}), "
                     f"temporal_compression {temporal_compression}, seed {seed}, color correction {'on' if color_correction else 'off'}, "
                     f"text K/V cache {'on' if cache_text_context else 'off'}")
        logging.info(f"FlashVSR+: input downscale {downscale_info}")
        logging.info(f"FlashVSR+: DiT tiling {_tiling_info(dit_tiled, dit_tiles, down, dit_overlap)}")
        logging.info(f"FlashVSR+: VAE tiling {_tiling_info(vae_tiled, vae_tiles, down, vae_overlap)}")

        chunks = math.ceil(((lq_frames - 1) // TEMPORAL_DOWNSAMPLE + 1) / CHUNK_LATENTS)
        # the DiT runs whole chunks, the latents after the clip's last frame are not decoded
        decoded_latents = 1 + math.ceil((frames - 1) * repeat / TEMPORAL_DOWNSAMPLE)
        # tiles that only cover the padding are not decoded
        decode_total = math.ceil(decoded_latents / CHUNK_LATENTS) * sum(y1 * down < out_h and x1 * down < out_w for x1, y1, _, _ in vae_tiles)
        progress = {"name": "DiT", "done": 0, "total": chunks * len(dit_tiles)}
        pbar = comfy.utils.ProgressBar(progress["total"])

        def step():
            comfy.model_management.throw_exception_if_processing_interrupted()
            progress["done"] += 1
            done, total = progress["done"], progress["total"]
            pbar.update_absolute(done, total)
            filled = 20 * done // total
            print(f"\rFlashVSR+ {progress['name']}: {done}/{total} |{'#' * filled}{'-' * (20 - filled)}| {100 * done / total:.1f}%", end="" if done < total else "\n", flush=True)

        # one noise field for the whole frame, so overlapping tiles start from the same noise
        generator = torch.Generator(device=device).manual_seed(seed)
        noise = torch.cat([torch.randn(1, LATENT_CHANNELS, CHUNK_LATENTS, lat_h, lat_w, generator=generator, device=device, dtype=dtype).cpu() for _ in range(chunks)], dim=2)

        latents = torch.zeros(1, LATENT_CHANNELS, noise.shape[2], lat_h, lat_w)
        weight = torch.zeros(lat_h, lat_w)
        mask = create_feather_mask(tile_h, tile_w, dit_overlap if len(dit_tiles) > 1 else 0)
        # model frame t shows padded frame 0 or 1 + (t - 1) // repeat, every padded frame past the clip shows its last frame
        timeline = [min(0 if t == 0 else 1 + (t - 1) // repeat, frames - 1) for t in range(1 + chunks * CHUNK_FRAMES)]
        # pinned input frames and decoder output buffers let the copies run while the GPU works, a blocking copy stalls it and its clocks drop
        async_copies = _async_copies(device) and comfy.model_management.is_device_cpu(comfy.model_management.intermediate_device())
        pinned = [images] if async_copies and _pin(images) else []
        try:
            context_kv = pipe["dit"].model.context_kv(pipe["prompt"].unsqueeze(0).to(device, dtype)) if cache_text_context and len(dit_tiles) > 1 else None
            for x1, y1, x2, y2 in dit_tiles:
                tile = _denoise(pipe["dit"], lq.crop(slice(y1 * down, y2 * down), slice(x1 * down, x2 * down)), timeline, noise[..., y1:y2, x1:x2], pipe["prompt"], cache_text_context, step, device, dtype, ram_share, context_kv)
                latents[..., y1:y2, x1:x2] += tile.float() * mask
                weight[y1:y2, x1:x2] += mask
            latents = (latents / weight)[:, :, :decoded_latents].to(decoder_dtype)
            del noise, context_kv
            # the decode restarts the bar
            progress.update(name="Decode", done=0, total=decode_total)
            pbar = comfy.utils.ProgressBar(decode_total)

            vae_h, vae_w = vae_tiles[0][3] - vae_tiles[0][1], vae_tiles[0][2] - vae_tiles[0][0]
            with comfy.model_prefetch.pause_malloc_graph():
                comfy.model_management.load_models_gpu([pipe["decoder"]], memory_required=max(_decoder_memory(vae_h * down, vae_w * down, decoder_dtype), _frame_memory(out_h, out_w) if color_correction else 0))
            # decoded chunks go to two pinned buffers in turn and are blended one chunk later, so the GPU decodes the next chunk while the CPU blends
            staging = []
            if async_copies:
                staging = [torch.empty(CHUNK_FRAMES // repeat * vae_h * down * vae_w * down * 3) for _ in range(2)]
                staging = [buffer for buffer in staging if _pin(buffer)]
                pinned += staging
            # tiles are blended straight into the output, their masks are normalized so the weights of every pixel sum to 1
            # allocated after the DiT: the K/V caches take their RAM share from the free RAM
            out = torch.zeros(frames, out_h, out_w, 3, device=comfy.model_management.intermediate_device())
            mask = create_feather_mask(vae_h * down, vae_w * down, vae_overlap * down if len(vae_tiles) > 1 else 0)
            weight = torch.zeros(dec_h * down, dec_w * down)
            for x1, y1, x2, y2 in vae_tiles:
                weight[y1 * down:y2 * down, x1 * down:x2 * down] += mask
            for x1, y1, x2, y2 in vae_tiles:
                region = (slice(y1 * down, y2 * down), slice(x1 * down, x2 * down))
                target = out[:, region[0], region[1]]
                tile_h, tile_w = target.shape[1:3]
                # nothing to decode for tiles that only cover the padding
                if tile_h == 0 or tile_w == 0:
                    continue
                tile_mask = (mask / weight[region])[:tile_h, :tile_w].to(device)
                pending = None
                # no enumerate: its reused result tuple would keep the previous chunk alive while the next one is decoded
                for start, chunk in _decode(pipe["decoder"].model, latents[..., y1:y2, x1:x2], lq.crop(*region), timeline, repeat, device, decoder_dtype):
                    chunk = chunk[0, :, :frames - start, :tile_h, :tile_w]
                    chunk = (chunk if len(vae_tiles) == 1 else chunk * tile_mask).movedim(0, -1)
                    if len(staging) < 2:
                        _blend(target, start, chunk.to(out.device), None)
                        step()
                    else:
                        staging.reverse()
                        staged = staging[0][:chunk.numel()].view(chunk.shape)
                        staged.copy_(chunk, non_blocking=True)
                        copied = torch.cuda.Event()
                        copied.record()
                        if pending is not None:
                            _blend(target, *pending)
                            step()
                        pending = (start, staged, copied)
                    del chunk
                if pending is not None:
                    _blend(target, *pending)
                    step()
        finally:
            # an interrupted chunk can still be copying from or to a pinned buffer
            comfy.model_management.synchronize()
            for tensor in pinned:
                comfy.model_management.unpin_memory(tensor)
        del lq, latents

        if color_correction:
            for i in range(frames):
                comfy.model_management.throw_exception_if_processing_interrupted()
                reference = _upscale(images[i:i + 1].to(device), out_h, out_w, 0, 0).add_(1.0).mul_(0.5)
                out[i:i + 1] = wavelet_color_correction(out[i:i + 1].to(device).movedim(-1, 0).unsqueeze(0), reference)[0].movedim(0, -1)
        else:
            out.clamp_(0.0, 1.0)
        return io.NodeOutput(out)


def _blend(target, start, chunk, copied):
    if copied is not None:
        copied.synchronize()
    target[start:start + chunk.shape[0]] += chunk


def _tiling_info(enabled, tiles, down, overlap):
    if not enabled:
        return "off"
    x1, y1, x2, y2 = tiles[0]
    rows, cols = len({t[1] for t in tiles}), len({t[0] for t in tiles})
    if len(tiles) == 1:
        return "on, clip fits in one tile"
    # the feather mask caps the overlap at half a tile
    return f"on, {len(tiles)} tiles ({cols}x{rows}) of {(x2 - x1) * down}x{(y2 - y1) * down} px, overlap {min(overlap, max(x2 - x1, y2 - y1) // 2) * down} px"


def _latent_tiles(height, width, tile, overlap, multiple=1):
    # tile and overlap in latent pixels, the tile is rounded up to a multiple of `multiple`
    tile = math.ceil(tile / multiple) * multiple
    if tile >= max(height, width):
        return [(0, 0, width, height)]
    return calculate_tile_coords(height, width, tile, overlap)


class FlashVSRPlusExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [FlashVSRPlusLoader, FlashVSRPlusUpscale]


async def comfy_entrypoint() -> FlashVSRPlusExtension:
    return FlashVSRPlusExtension()
