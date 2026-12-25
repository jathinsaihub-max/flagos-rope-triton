import triton
import triton.language as tl

@triton.jit
def _rope_qk(Q, K, CACHE, POS, q_st, q_sh, k_st, k_sh, HQ,
             HALF: tl.constexpr, BLOCK: tl.constexpr):
    t = tl.program_id(0)
    h = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    mask = offs < HALF
    row = CACHE + tl.load(POS + t) * (2 * HALF)
    cos = tl.load(row + offs, mask=mask, other=0.0).to(tl.float32)
    sin = tl.load(row + HALF + offs, mask=mask, other=0.0).to(tl.float32)
    if h < HQ:
        base = Q + t * q_st + h * q_sh
    else:
        base = K + t * k_st + (h - HQ) * k_sh
    x1 = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(base + HALF + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(base + offs, (x1 * cos - x2 * sin).to(Q.dtype.element_ty), mask=mask)
    tl.store(base + HALF + offs, (x2 * cos + x1 * sin).to(Q.dtype.element_ty), mask=mask)

def rope(q, k, pos, cache, num_warps=None):
    """In place. q, k: [T, H, D]; cache: [max_pos, D], contiguous."""
    T, HQ, D = q.shape
    HALF = D // 2
    if num_warps is None:
        num_warps = 4 if T < 8 else 1
    _rope_qk[(T, HQ + k.shape[1])](
        q, k, cache, pos, q.stride(0), q.stride(1), k.stride(0), k.stride(1),
        HQ, HALF=HALF, BLOCK=triton.next_power_of_2(HALF), num_warps=num_warps)
    return q, k
