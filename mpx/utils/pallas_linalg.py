"""Small dense solves as single Pallas (Triton) kernels for the GPU.

A jnp.linalg / jax.scipy solve of a small matrix (tens of rows) on the GPU becomes a chain of cuSOLVER / cuBLAS
kernels (getrf, potrf, batched trsm, pointer-array setup). For the sizes of an MPC problem those calls take far
longer on the host than on the GPU, leave the GPU idle around them, and cannot be recorded into an XLA command
buffer (CUDA graph). Here a solve is one Gauss-Jordan kernel held in registers, one program per matrix; vmap adds
grid dimensions, so a batch of solves is one launch.

Measured on a 25-node humanoid-legs MPC (nx = 37, nu = 12; crocoddyl_mpx_benchmark): with these solves the whole
SQP solve runs as one CUDA graph, see gpu_sqp.py.
"""
from functools import partial

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu


def pow2(n):
    """Smallest power of two >= n (Triton block shapes must be powers of two)."""
    return 1 << max(0, (n - 1).bit_length())


def gauss_jordan(A, B, n, pivot):
    """In-kernel Gauss-Jordan elimination on register arrays: returns A[:n, :n]⁻¹ B for a (P, P) A whose rows and
    columns past n are the identity and a (P, K) B. pivot=False is enough for symmetric positive definite A."""
    P, K = A.shape[0], B.shape[1]
    ra = lax.broadcasted_iota(jnp.int32, (P, P), 0)
    ca = lax.broadcasted_iota(jnp.int32, (P, P), 1)
    rb = lax.broadcasted_iota(jnp.int32, (P, K), 0)
    r1 = lax.broadcasted_iota(jnp.int32, (P,), 0)
    zero = jnp.zeros((), A.dtype)

    def row(M, r, i):
        return jnp.sum(jnp.where(r == i, M, zero), axis=0)

    def step(j, carry):
        A, B = carry
        if pivot:
            colj = jnp.sum(jnp.where(ca == j, A, zero), axis=1)
            score = jnp.where(r1 >= j, jnp.abs(colj), -1.0)
            p = jnp.min(jnp.where(score == jnp.max(score), r1, P))
            Aj, Ap, Bj, Bp = row(A, ra, j), row(A, ra, p), row(B, rb, j), row(B, rb, p)
            A = jnp.where(ra == j, Ap[None, :], jnp.where(ra == p, Aj[None, :], A))
            B = jnp.where(rb == j, Bp[None, :], jnp.where(rb == p, Bj[None, :], B))
        colj = jnp.sum(jnp.where(ca == j, A, zero), axis=1)
        rowA, rowB = row(A, ra, j), row(B, rb, j)
        inv_piv = 1.0 / jnp.sum(jnp.where(r1 == j, colj, zero))
        rowA, rowB = rowA * inv_piv, rowB * inv_piv
        A = jnp.where(ra == j, rowA[None, :], A - colj[:, None] * rowA[None, :])
        B = jnp.where(rb == j, rowB[None, :], B - colj[:, None] * rowB[None, :])
        return A, B

    return lax.fori_loop(0, n, step, (A, B))[1]


def _solve_kernel(a_ref, b_ref, o_ref, *, n, pivot):
    o_ref[...] = gauss_jordan(a_ref[...], b_ref[...], n, pivot)


def num_warps(P):
    return 4 if P <= 32 else 8


def _solve_raw(A, B, pivot):
    n, k = B.shape
    P, K = pow2(n), pow2(k)
    Ap = jnp.eye(P, dtype=A.dtype).at[:n, :n].set(A)
    Bp = jnp.zeros((P, K), B.dtype).at[:n, :k].set(B)
    out = pl.pallas_call(partial(_solve_kernel, n=n, pivot=pivot),
                         out_shape=jax.ShapeDtypeStruct((P, K), B.dtype),
                         compiler_params=plgpu.CompilerParams(num_warps=num_warps(P)))(Ap, Bp)
    return out[:n, :k]


def solve(A, B, pivot=True):
    """A⁻¹ B for one square A (vmap for batches); B is (n,) or (n, k). pivot=False is enough for SPD A.
    Differentiable in forward and reverse mode through lax.custom_linear_solve (its solves, and their transposes,
    are this kernel)."""
    vec = B.ndim == 1
    B2 = B[:, None] if vec else B
    X = lax.custom_linear_solve(lambda x: A @ x, B2,
                                solve=lambda _, b: _solve_raw(lax.stop_gradient(A), b, pivot),
                                transpose_solve=lambda _, b: _solve_raw(lax.stop_gradient(A).T, b, pivot),
                                symmetric=not pivot)
    return X[:, 0] if vec else X


def spd_solve(A, B):
    """A⁻¹ B for symmetric positive definite A (no pivoting)."""
    return solve(A, B, pivot=False)


def inv(A):
    """A⁻¹ (partial pivoting)."""
    return solve(A, jnp.eye(A.shape[-1], dtype=A.dtype), pivot=True)
