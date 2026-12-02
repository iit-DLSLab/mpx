"""The whole LQR step of the primal-dual SQP (sequential Riccati recursion, rollout and dual update) as two Pallas
(Triton) kernels, for single-OCP MPC on an NVIDIA GPU.

mpx solves the SQP's LQR with either the sequential recursion (one lax.scan step per node: dozens of small kernels
each, T times in a row) or the O(log T) parallel scan (fewer dependent steps, but an n×n inverse and several more
matrix products in every combine). For one OCP of tens of nodes both are limited by kernel launches. Here:

  - one kernel runs the backward recursion over all T nodes (optimizers.tvlqr / primal_tvlqr.lqr_step, the same
    arithmetic), keeping the value function P, p in registers; the only solve is the m×m gain system (in-register
    Gauss-Jordan, no pivoting: it is symmetric positive definite);
  - one kernel runs the forward rollout (optimizers.rollout: dX, dU from dX[0] = c[0]) and the dual update
    (optimizers.dual_lqr: dV = P dX + p).

Matrices are zero-padded to powers of two (Triton's block shapes; n + 1 so the affine term k rides in a spare column
of the gain system); the padding stays zero through the recursion. Not differentiable (no JVP / transpose rules for
the kernels); vmap works (one program per OCP).

Options (lqr_solve), for tuning:
  precision  "highest" (default): full float32 matrix products (no tensor cores); "tf32x3": Triton's 3-pass TF32,
             on tensor cores with close to float32 accuracy (not plain TF32, which is too coarse for this SQP).
             float64 inputs always use full precision.
  num_warps  4 / 8 (default) / 16: more warps hold fewer registers per thread (the recursion keeps about six
             padded n×n matrices live), at the cost of more synchronization.
  unroll     False (default): a loop over the nodes, loading each node's matrices by the loop index;
             True: the loop unrolled when traced (static offsets; longer compile).
  interpret  False (default): compile with Triton; True: Pallas interpret mode, the same kernel code run as plain
             JAX operations (slow, any backend, no shared-memory limit). For checking the kernels' arithmetic,
             e.g. in float64.

Shared memory: the kernels are sized for GPUs with 99 KB (101,376 bytes) of shared memory per block, the limit of
Ampere and Ada GeForce / workstation GPUs (sm_86 / sm_89: RTX A6000, RTX 4070 Laptop, ...). In float32 every variant
fits (about half of the float64 figures below) and was checked on an RTX A6000, which has the same shared-memory and
register limits as the RTX 4070.
float64: compiled, the padded 64×64 float64 matrices need about 104–120 KB of shared memory per program (requested
on an RTX A6000 for n = 37, m = 12), more than 99 KB, so it fails to launch on these GPUs with RESOURCE_EXHAUSTED;
GPUs with more shared memory per block (A100, H100) may run it. Use interpret=True to check the float64 arithmetic.
"""
from functools import partial

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu

from mpx.utils.pallas_linalg import gauss_jordan, pow2


_PRECISIONS = {"highest": lax.Precision.HIGHEST, "tf32x3": lax.DotAlgorithmPreset.TF32_TF32_F32_X3}


def _dotter(precision, dtype):
    prec = lax.Precision.HIGHEST if jnp.dtype(dtype) == jnp.float64 else _PRECISIONS[precision]
    return lambda a, b: jnp.dot(a, b, precision=prec)


def _loop(T, body, init, unroll):
    """body(i, carry) for i = 0..T-1, as a fori_loop or unrolled (i a Python int)."""
    if not unroll:
        return lax.fori_loop(0, T, body, init)
    carry = init
    for i in range(T):
        carry = body(i, carry)
    return carry


def _sym(X):
    return 0.5 * (X + X.T)


def _mv(Mat, x):
    """Mat @ x (tl.dot needs both sides ≥ 16 wide, so matrix-vector products are a broadcast and a sum)."""
    return jnp.sum(Mat * x[None, :], axis=1)


def _mtv(Mat, x):
    """Mat.T @ x."""
    return jnp.sum(Mat * x[:, None], axis=0)


def _backward_kernel(Q_ref, q_ref, R_ref, r_ref, M_ref, A_ref, B_ref, c_ref, K_ref, k_ref, P_ref, p_ref,
                     *, T, n, m, precision, unroll, dtype):
    Np, Mp = Q_ref.shape[-1], R_ref.shape[-1]
    _dot = _dotter(precision, dtype)
    col = lax.broadcasted_iota(jnp.int32, (Mp, Np), 1)
    P_T, p_T = Q_ref[T], q_ref[T]
    P_ref[T] = P_T
    p_ref[T] = p_T

    def step(i, carry):                       # primal_tvlqr.lqr_step at node t = T-1-i
        P, p = carry
        t = T - 1 - i
        A, B, c = A_ref[t], B_ref[t], c_ref[t + 1]
        AtP = _dot(A.T, P)
        BtP = _dot(B.T, P)
        H = _dot(BtP, A) + M_ref[t].T                                     # (Mp, Np), columns ≥ n are zero
        h = _mtv(B, p) + _mv(BtP, c) + r_ref[t]
        G = _sym(R_ref[t] + _dot(BtP, B))                                 # identity past m (R is padded so)
        KK = -gauss_jordan(G, H + jnp.where(col == n, h[:, None], 0.0), m, pivot=False)   # -G⁻¹ [H | h]
        K = jnp.where(col < n, KK, 0.0)
        k = jnp.sum(jnp.where(col == n, KK, 0.0), axis=1)
        P = _sym(Q_ref[t] + _sym(_dot(AtP, A)) + _dot(K.T, H))
        p = q_ref[t] + _mtv(A, p) + _mv(AtP, c) + _mtv(K, h)
        K_ref[t] = K
        k_ref[t] = k
        P_ref[t] = P
        p_ref[t] = p
        return P, p

    _loop(T, step, (P_T, p_T), unroll)


def _forward_kernel(K_ref, k_ref, P_ref, p_ref, A_ref, B_ref, c_ref, X_ref, U_ref, V_ref, *, T, unroll):
    def step(t, x):                           # optimizers.rollout and dual_lqr
        u = _mv(K_ref[t], x) + k_ref[t]
        X_ref[t] = x
        U_ref[t] = u
        V_ref[t] = _mv(P_ref[t], x) + p_ref[t]
        return _mv(A_ref[t], x) + _mv(B_ref[t], u) + c_ref[t + 1]

    x = _loop(T, step, c_ref[0], unroll)
    X_ref[T] = x
    V_ref[T] = _mv(P_ref[T], x) + p_ref[T]


def lqr_solve(Q, q, R, r, M, A, B, c, num_warps=8, precision="highest", unroll=False, interpret=False):
    """The LQR step of optimizers.compute_search_direction:
        K, k, P, p = tvlqr(Q, q, R, r, M, A, B, c[1:]);  dX, dU = rollout(K, k, c[0], A, B, c[1:]);
        dV = dual_lqr(dX, P, p)
    Shapes: Q (T+1, n, n), q (T+1, n), R (T, m, m), r (T, m), M (T, n, m), A (T, n, n), B (T, n, m), c (T+1, n)
    (c[0] = x0 - X[0], c[t+1] = f(X[t], U[t]) - X[t+1]). Returns dX (T+1, n), dU (T, m), dV (T+1, n), K (T, m, n).
    num_warps, precision, unroll, interpret: see the module docstring (and its float64 note)."""
    if precision not in _PRECISIONS:
        raise ValueError(f"precision must be one of {sorted(_PRECISIONS)}, got {precision!r}")
    T, n, m = A.shape[0], A.shape[1], B.shape[2]
    Np, Mp, Tp = max(pow2(n + 1), 16), max(pow2(m), 16), pow2(T + 1)
    dt = Q.dtype

    def pad(x, *shape):
        return jnp.zeros(shape, dt).at[tuple(slice(0, s) for s in x.shape)].set(x)

    Rp = pad(R, Tp, Mp, Mp) + jnp.diag((jnp.arange(Mp) >= m).astype(dt))[None]
    Ap, Bp, cp = pad(A, Tp, Np, Np), pad(B, Tp, Np, Mp), pad(c, Tp, Np)
    params = plgpu.CompilerParams(num_warps=num_warps)
    sds = jax.ShapeDtypeStruct
    K, k, P, p = pl.pallas_call(
        partial(_backward_kernel, T=T, n=n, m=m, precision=precision, unroll=unroll, dtype=dt),
        out_shape=(sds((Tp, Mp, Np), dt), sds((Tp, Mp), dt), sds((Tp, Np, Np), dt), sds((Tp, Np), dt)),
        compiler_params=params,
        interpret=interpret,
    )(pad(Q, Tp, Np, Np), pad(q, Tp, Np), Rp, pad(r, Tp, Mp), pad(M, Tp, Np, Mp), Ap, Bp, cp)
    X, U, V = pl.pallas_call(
        partial(_forward_kernel, T=T, unroll=unroll),
        out_shape=(sds((Tp, Np), dt), sds((Tp, Mp), dt), sds((Tp, Np), dt)),
        compiler_params=params,
        interpret=interpret,
    )(K, k, P, p, Ap, Bp, cp)
    return X[:T + 1, :n], U[:T, :m], V[:T + 1, :n], K[:T, :m, :n]
