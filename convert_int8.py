# Converts models/FlashVSR_Plus/<mode>/dit.safetensors to dit_int8.safetensors (int8 ConvRot linears, rest bf16).
# Run with the ComfyUI python: python custom_nodes/FlashVSR_Plus/convert_int8.py turbo [models/FlashVSR_Plus folder]
import json
import os
import re
import sys

import torch
from comfy_kitchen.backends.eager.quantization import quantize_int8_convrot_weight
from safetensors.torch import load_file, save_file

GROUP_SIZE = 256
LINEAR = re.compile(r"blocks\.\d+\.((self|cross)_attn\.[qkvo]|ffn\.[02])\.weight$")


def convert(mode, root=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "models", "FlashVSR_Plus")):
    if mode not in ("turbo", "base"):
        raise ValueError(f"Unknown FlashVSR+ mode {mode!r}")
    folder = os.path.join(root, mode)
    sd = load_file(os.path.join(folder, "dit.safetensors"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out, layers = {}, {}
    for key, value in sd.items():
        if LINEAR.match(key):
            q, scale = quantize_int8_convrot_weight(value.to(device, torch.float32), GROUP_SIZE)
            out[key] = q.cpu()
            out[key[:-len("weight")] + "weight_scale"] = scale.float().reshape(-1, 1).cpu()
            layers[key[:-len(".weight")]] = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": GROUP_SIZE}
        else:
            out[key] = value.to(torch.bfloat16)
    metadata = {"_quantization_metadata": json.dumps({"format_version": "1.0", "layers": layers})}
    path = os.path.join(folder, "dit_int8.safetensors")
    save_file(out, path, metadata=metadata)
    print(f"Wrote {path} with {len(layers)} int8 layers")


if __name__ == "__main__":
    convert(*sys.argv[1:3] or ["turbo"])
