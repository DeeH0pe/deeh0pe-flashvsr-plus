import logging
import math
import os

import torch.nn.functional as F

import comfy.model_management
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


def _config(mode, **kwargs):
    return stream_config_for_mode(mode, device=str(comfy.model_management.get_torch_device()), attn_kernel="comfy", **kwargs)


def _paths(mode):
    # mode comes from INFERENCE_MODES, the file names are fixed
    return ModelPaths(
        dit=os.path.join(MODELS_ROOT, mode, "dit.safetensors"),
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
            ],
            outputs=[FlashVSRPipe.Output(display_name="pipe")],
        )

    @classmethod
    def execute(cls, mode) -> io.NodeOutput:
        if mode not in INFERENCE_MODES:
            raise ValueError(f"Unknown FlashVSR+ mode {mode!r}")
        bundle = build_model_bundle(_config(mode), _paths(mode))
        bundle.denoiser.to(comfy.model_management.unet_offload_device())
        return io.NodeOutput({"mode": mode, "bundle": bundle.eval()})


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
                io.Combo.Input("temporal_compression", options=["4", "2", "1"], default="4", tooltip="Lower to 2 or 1 for videos with large motion."),
                io.Int.Input("decode_every", default=0, min=0, max=1024, step=4, tooltip="0 decodes the whole video at once, a multiple of 4 decodes in segments to save memory."),
                io.Boolean.Input("color_correction", default=False),
                io.Int.Input("seed", default=1, min=0, max=0xffffffffffffffff),
            ],
            outputs=[io.Image.Output()],
        )

    @classmethod
    def execute(cls, pipe, images, scale, temporal_compression, decode_every, color_correction, seed) -> io.NodeOutput:
        frames, height, width = images.shape[:3]
        out_h, out_w = round(height * scale), round(width * scale)
        pad_h, pad_w = -out_h % INPUT_MULTIPLE, -out_w % INPUT_MULTIPLE

        video = images.movedim(-1, 1).float() * 2.0 - 1.0
        video = F.interpolate(video, size=(out_h, out_w), mode="bicubic", align_corners=False).clamp(-1.0, 1.0)
        video = F.pad(video, (0, pad_w, 0, pad_h), mode="replicate")
        video = video.movedim(0, 1).unsqueeze(0)

        config = _config(
            pipe["mode"],
            seed=seed,
            decode_every=decode_every or "auto",
            temporal_compression=int(temporal_compression),
            color_correction=color_correction,
        )
        bundle = pipe["bundle"]
        device = comfy.model_management.get_torch_device()
        comfy.model_management.unload_all_models()
        bundle.denoiser.to(device)
        bundle.decoder.module.to(device)

        # same chunk count as StreamRunner: frames on the model's temporal grid, 4 latents per chunk
        expanded = 1 + (target_frame_count(frames, int(temporal_compression)) - 1) * (TEMPORAL_DOWNSAMPLE // int(temporal_compression))
        latents = (expanded - 1) // TEMPORAL_DOWNSAMPLE + 1
        total = math.ceil(latents / config.streaming.chunk_latents)
        pbar = comfy.utils.ProgressBar(total)
        done = 0

        def progress(message):
            comfy.model_management.throw_exception_if_processing_interrupted()
            logging.info(f"FlashVSR+: {message}")

        def step():
            nonlocal done
            comfy.model_management.throw_exception_if_processing_interrupted()
            done += 1
            pbar.update_absolute(done, total)
            filled = 20 * done // total
            print(f"\rFlashVSR+ DiT: {done}/{total} |{'#' * filled}{'-' * (20 - filled)}| {100 * done / total:.1f}%", end="" if done < total else "\n", flush=True)

        try:
            result = FlashVSRInferencePipeline(config, bundle).infer(InferenceRequest(lq_video=video, context=bundle.context), progress=progress, step=step)
        finally:
            bundle.denoiser.to(comfy.model_management.unet_offload_device())
            bundle.decoder.module.to(comfy.model_management.unet_offload_device())
            comfy.model_management.soft_empty_cache()

        out = result.video[0, :, :frames, :out_h, :out_w].movedim(0, -1)
        out = out.float().add(1.0).mul(0.5).clamp(0.0, 1.0)
        return io.NodeOutput(out.to(comfy.model_management.intermediate_device()))


class FlashVSRPlusExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [FlashVSRPlusLoader, FlashVSRPlusUpscale]


async def comfy_entrypoint() -> FlashVSRPlusExtension:
    return FlashVSRPlusExtension()
