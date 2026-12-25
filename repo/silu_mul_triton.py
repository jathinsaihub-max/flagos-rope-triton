import torch, triton
import triton.language as tl

@triton.jit
def _kernel(X, Y, sx, sy, D, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < D
    a = tl.load(X + row * sx + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(X + row * sx + D + cols, mask=mask, other=0.0).to(tl.float32)
    y = a * tl.sigmoid(a) * b
    tl.store(Y + row * sy + cols, y.to(Y.dtype.element_ty), mask=mask)

def silu_mul(x):
    x = x.contiguous()
    M, D = x.shape[0], x.shape[1] // 2
    y = x.new_empty((M, D))
    BLOCK, warps = (2048, 2) if M <= 256 else (512, 8)
    _kernel[(M, triton.cdiv(D, BLOCK))](x, y, x.stride(0), y.stride(0), D,
                                        BLOCK=BLOCK, num_warps=warps)
    return y
