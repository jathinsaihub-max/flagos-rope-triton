import torch, triton
import triton.language as tl

@triton.jit
def _kernel(X, W, Y, stride, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    y = x * w / tl.sqrt(tl.sum(x * x, axis=0) / N + eps)
    tl.store(Y + row * stride + cols, y.to(Y.dtype.element_ty), mask=mask)

def rmsnorm(x, w, eps=1e-6):
    x = x.contiguous()
    M, N = x.shape
    y = torch.empty_like(x)
    _kernel[(M,)](x, w, y, x.stride(0), N, eps,
                  BLOCK=triton.next_power_of_2(N), num_warps=16)
    return y
