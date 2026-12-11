import triton
import triton.language as tl

BLOCK = 2048


@triton.jit
def _bias_relu(y_ptr, bias_ptr, res_ptr, hw, channels, HAS_RES: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(1)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < hw
    offs = row.to(tl.int64) * hw + offs
    y = tl.load(y_ptr + offs, mask=mask).to(tl.float32) + tl.load(bias_ptr + row % channels).to(tl.float32)
    if HAS_RES:
        y += tl.load(res_ptr + offs, mask=mask).to(tl.float32)
    tl.store(y_ptr + offs, tl.maximum(y, 0.0).to(y_ptr.dtype.element_ty), mask=mask)


def bias_relu_(y, bias, res=None):
    """y = relu(y + bias[:, None, None] + res) in place, for contiguous NCHW y and res.
    One pass instead of separate bias, residual and ReLU kernels: the broadcast bias add alone is slower than a ReLU on ROCm."""
    n, c, h, w = y.shape
    _bias_relu[(triton.cdiv(h * w, BLOCK), n * c)](y, bias, y if res is None else res.contiguous(), h * w, c, res is not None, BLOCK=BLOCK, num_warps=8)
    return y
