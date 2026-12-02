"""A faster GPU path for mpx's primal-dual SQP step (optimizers.mpc), for problems small enough that the solve is
limited by kernel launches rather than arithmetic (a single robot's MPC: tens of states, tens of nodes).

Three changes, each usable on its own:

1. One forward pass per function (compute_search_direction_onepass). optimizers.compute_search_direction evaluates
   the dynamics for the defects (model_evaluator_helper), again for trajax's Jacobians on T+1 nodes, and again in
   reverse mode for the Lagrangian gradient. Here jacfwd of the dynamics returns f, A and B together, and the
   Lagrangian gradient is assembled from them:
       q_t = ∇ₓℓ_t + A_tᵀ V_{t+1} − V_t,   r_t = ∇ᵤℓ_t + B_tᵀ V_{t+1}
   (the gradient of optimizers.lagrangian). The cost value and gradient come from one value_and_grad pass.
2. Small dense solves as Pallas kernels (pallas_linalg.py) in the Riccati recursion instead of cuSOLVER / cuBLAS
   calls (linalg="pallas"); with the dynamics' own solves also written with pallas_linalg, nothing in the step is a
   library call, and the whole solve can be recorded as one CUDA graph (enable_cuda_graphs).
3. Optionally (fused_combine=True), each combine step of the parallel-scan Riccati as one Pallas kernel: the
   inverse and all the products of the combine together, instead of one solve kernel plus a dozen small XLA kernels.

On crocoddyl_mpx_benchmark's 25-node humanoid-legs MPC (nx = 37, nu = 12, 10 SQP iterations per solve) 1. + 2. +
CUDA graphs (with the same treatment of its dynamics) took a solve from 100.7 to 63.9 ms on an RTX 4070 Laptop and
from 66.1 to 44.7 ms on an RTX 5080, with the same closed-loop result, and compiled about 3x faster.
fused_combine has not been measured yet, and is float32 only (Triton's dot).
"""
import os
from functools import partial

import jax
import jax.numpy as jnp
from jax import lax, vmap
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu
from trajax.optimizers import quadratize

from mpx.jax_ocp_solvers.jax_ocp_solvers import optimizers
from mpx.utils import pallas_linalg as PLA
from mpx.utils import pallas_riccati

# XLA command buffers (CUDA graphs) for everything, while loops included. They must be set before JAX initializes
# its GPU backend, i.e. before the first jax computation.
CUDA_GRAPH_FLAGS = ("--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUBLASLT,CUSTOM_CALL,CUDNN,DYNAMIC_SLICE_FUSION,"
                    "CONDITIONAL,WHILE --xla_gpu_graph_min_graph_size=1")


def enable_cuda_graphs():
    """Append CUDA_GRAPH_FLAGS to XLA_FLAGS. Call before any JAX computation (the flags are read once). Only helps
    once the solve has no cuSOLVER / cuBLAS solves left (they cannot be recorded and split the graph)."""
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + CUDA_GRAPH_FLAGS).strip()


# ---------------------------------------------------------------------------------------------- Riccati recursions
def _decompose(e, n):
    """A parallel-scan element of optimizers.tvlqr_gpu: rows [A (n); c (1); C (n); p (1); P (n)] of an (3n+2, n)."""
    return e[:n], e[n], e[n + 1:2 * n + 1], e[2 * n + 1], e[-n:]


def _combine(inv, n, next, prev):
    """optimizers.tvlqr_gpu's combine with one inverse: (I + P_r C_l) = (I + C_l P_r)ᵀ as C and P are symmetric."""
    A_l, c_l, C_l, p_l, P_l = _decompose(prev, n)
    A_r, c_r, C_r, p_r, P_r = _decompose(next, n)
    Z = inv(jnp.eye(n, dtype=A_l.dtype) + C_l @ P_r)
    ArZ = A_r @ Z
    AlTZT = A_l.T @ Z.T
    return jnp.concatenate([ArZ @ A_l,
                            (ArZ @ (c_l - C_l @ p_r) + c_r)[None],
                            ArZ @ C_l @ A_r.T + C_r,
                            (AlTZT @ (p_r + P_r @ c_l) + p_l)[None],
                            AlTZT @ P_r @ A_l + P_l])


def _combine_kernel(Al, cl, Cl, pl_, Pl, Ar, cr, Cr, pr, Pr, oA, oc, oC, op, oP, *, n):
    """_combine for one pair, entirely in registers: (N, N) matrices / (N,) vectors zero-padded past n."""
    hi = lax.Precision.HIGHEST
    dot = partial(jnp.dot, precision=hi)
    mv = lambda M, v: jnp.sum(M * v[None, :], axis=1)        # noqa: E731  M v
    mtv = lambda M, v: jnp.sum(M * v[:, None], axis=0)       # noqa: E731  Mᵀ v
    A_l, c_l, C_l, p_l, P_l = Al[...], cl[...], Cl[...], pl_[...], Pl[...]
    A_r, c_r, C_r, p_r, P_r = Ar[...], cr[...], Cr[...], pr[...], Pr[...]
    N = A_l.shape[0]
    eye = (lax.broadcasted_iota(jnp.int32, (N, N), 0) == lax.broadcasted_iota(jnp.int32, (N, N), 1)).astype(
        A_l.dtype)
    Z = PLA.gauss_jordan(eye + dot(C_l, P_r), eye, n, pivot=True)
    ArZ = dot(A_r, Z)
    ZAl = dot(Z, A_l)                                         # (A_lᵀ Zᵀ)ᵀ
    oA[...] = dot(ArZ, A_l).astype(oA.dtype)
    oc[...] = (mv(ArZ, c_l - mv(C_l, p_r)) + c_r).astype(oc.dtype)
    oC[...] = (dot(dot(ArZ, C_l), A_r.T) + C_r).astype(oC.dtype)
    op[...] = (mtv(ZAl, p_r + mv(P_r, c_l)) + p_l).astype(op.dtype)
    oP[...] = (dot(dot(ZAl.T, P_r), A_l) + P_l).astype(oP.dtype)


def _combine_fused(n, next, prev):
    """_combine as one Pallas kernel (vmap over pairs adds a grid dimension)."""
    N = max(PLA.pow2(n), 16)                                  # tl.dot needs dims >= 16
    padm = lambda M: jnp.zeros((N, N), M.dtype).at[:n, :n].set(M)  # noqa: E731
    padv = lambda v: jnp.zeros((N,), v.dtype).at[:n].set(v)        # noqa: E731
    A_l, c_l, C_l, p_l, P_l = _decompose(prev, n)
    A_r, c_r, C_r, p_r, P_r = _decompose(next, n)
    dt = A_l.dtype
    shapes = [jax.ShapeDtypeStruct((N, N), dt), jax.ShapeDtypeStruct((N,), dt)] * 2 + [jax.ShapeDtypeStruct((N, N), dt)]
    A, c, C, p, P = pl.pallas_call(partial(_combine_kernel, n=n), out_shape=shapes,
                                   compiler_params=plgpu.CompilerParams(num_warps=PLA.num_warps(N)))(
        padm(A_l), padv(c_l), padm(C_l), padv(p_l), padm(P_l), padm(A_r), padv(c_r), padm(C_r), padv(p_r), padm(P_r))
    return jnp.concatenate([A[:n, :n], c[None, :n], C[:n, :n], p[None, :n], P[:n, :n]])


def make_tvlqr_gpu(spd_solve=PLA.spd_solve, inv=PLA.inv, fused_combine=False):
    """optimizers.tvlqr_gpu (O(log T) parallel-scan Riccati, https://ieeexplore.ieee.org/document/9697418) with the
    given small solves, or with each combine step as one Pallas kernel (fused_combine). Same signature and result."""

    def tvlqr_gpu(Q, q, R, r, M, A, B, c):
        T, n = Q.shape[0] - 1, Q.shape[1]
        combine = partial(_combine_fused, n) if fused_combine else partial(_combine, inv, n)
        Rinv = vmap(lambda R_: spd_solve(R_, jnp.eye(R_.shape[0], dtype=R_.dtype)))(R)
        BRinv, MRinv = B @ Rinv, M @ Rinv
        MT, BT = jnp.swapaxes(M, 1, 2), jnp.swapaxes(B, 1, 2)
        z = lambda *s: jnp.zeros(s, Q.dtype)  # noqa: E731
        elems = jnp.concatenate([
            jnp.concatenate([A - BRinv @ MT, z(1, n, n)]),
            jnp.concatenate([(c - jnp.einsum("tnm,tm->tn", BRinv, r))[:, None], z(1, 1, n)]),
            jnp.concatenate([BRinv @ BT, z(1, n, n)]),
            q[:, None] - jnp.concatenate([jnp.einsum("tnm,tm->tn", MRinv, r)[:, None], z(1, 1, n)]),
            Q - jnp.concatenate([MRinv @ MT, z(1, n, n)]),
        ], axis=1)
        result = lax.associative_scan(lambda a, b: vmap(combine)(a, b), elems, reverse=True)
        P, p = result[:, -n:, :], result[:, 2 * n + 1, :]

        def gains(t):
            BtP = B[t].T @ P[t + 1]
            H = BtP @ A[t] + M[t].T
            h = B[t].T @ p[t + 1] + BtP @ c[t] + r[t]
            K_k = spd_solve(R[t] + BtP @ B[t], -jnp.hstack((H, h[:, None])))
            return K_k[:, :-1], K_k[:, -1]

        K, k = vmap(gains)(jnp.arange(T))
        return K, k, P, p

    return tvlqr_gpu


def make_tvlqr(spd_solve=PLA.spd_solve):
    """optimizers.tvlqr (sequential backward Riccati scan, primal_tvlqr.lqr_step) with the given spd_solve for the
    m×m gain system. Same signature and result."""
    sym = lambda X: 0.5 * (X + X.T)  # noqa: E731

    def tvlqr(Q, q, R, r, M, A, B, c):
        T, n = Q.shape[0] - 1, Q.shape[1]

        def f(carry, t):
            P, p = carry
            AtP = A[t].T @ P
            BtP = B[t].T @ P
            H = BtP @ A[t] + M[t].T
            h = B[t].T @ p + BtP @ c[t] + r[t]
            K_k = spd_solve(sym(R[t] + BtP @ B[t]), -jnp.hstack((H, h[:, None])))
            K, k = K_k[:, :-1], K_k[:, -1]
            P = sym(Q[t] + sym(AtP @ A[t]) + K.T @ H)
            p = q[t] + A[t].T @ p + AtP @ c[t] + K.T @ h
            return (P, p), (K, k, P, p)

        K, k, P, p = lax.scan(f, (Q[T], q[T]), jnp.arange(T), T, reverse=True)[1]
        return K, k, jnp.concatenate([P, Q[T][None]]), jnp.concatenate([p, q[T][None]])

    return tvlqr


def lqr_solvers(limited_memory, linalg="pallas", fused_combine=False):
    """(tvlqr, rollout) for the sequential (limited_memory) or parallel-scan recursion; linalg "pallas" or "lapack"
    (jax_ocp_solvers' own, cuSOLVER / cuBLAS on the GPU)."""
    if limited_memory:
        return (make_tvlqr() if linalg == "pallas" else optimizers.tvlqr), optimizers.rollout
    if linalg == "pallas" or fused_combine:
        return make_tvlqr_gpu(fused_combine=fused_combine), optimizers.rollout_gpu
    return optimizers.tvlqr_gpu, optimizers.rollout_gpu


# ---------------------------------------------------------------------------------------------- SQP step
def _value_and_jacfwd(f):
    """x, u, t -> (f(x, u, t), (∂f/∂x, ∂f/∂u)) from one forward-mode pass."""
    def g(*a):
        y = f(*a)
        return y, y

    def h(x, u, t):
        (Jx, Ju), y = jax.jacfwd(g, argnums=(0, 1), has_aux=True)(x, u, t)
        return y, Jx, Ju

    return h


def compute_search_direction_onepass(cost, dynamics, hessian_approx, limited_memory, x0, X, U, V,
                                     regularization=1e-3, linalg="pallas", fused_combine=False,
                                     riccati_kernel=False):
    """optimizers.compute_search_direction from one forward pass over the dynamics and one value-and-gradient pass
    over the cost (plus hessian_approx). cost(x, u, t), dynamics(x, u, t), hessian_approx(x, u, t) -> (Q, R, M) or
    None (trajax's quadratize). Returns dX, dU, dV, q, r, the cost g, the defects c and the Riccati gains K.
    riccati_kernel: the LQR step (sequential Riccati, rollout, dual update) as two Pallas kernels
    (pallas_riccati.py; overrides limited_memory / linalg / fused_combine; not differentiable)."""
    T, n, m = U.shape[0], X.shape[1], U.shape[1]
    Upad = jnp.pad(U, [[0, 1], [0, 0]])
    ts = jnp.arange(T + 1)

    F, A, B = vmap(_value_and_jacfwd(dynamics))(X[:-1], U, jnp.arange(T))
    costs, (gx, gu) = vmap(jax.value_and_grad(cost, argnums=(0, 1)))(X, Upad, ts)
    if hessian_approx is None:
        Q, R_pad, M_pad = quadratize(cost)(X, Upad, ts)
    else:
        Q, R_pad, M_pad = vmap(hessian_approx)(X, Upad, ts)
    Q = Q + regularization * jnp.eye(n, dtype=X.dtype)[None]
    R = R_pad[:-1] + regularization * jnp.eye(m, dtype=X.dtype)[None]
    M = M_pad[:-1]

    q = gx - V + jnp.pad(jnp.einsum("tij,ti->tj", A, V[1:]), [[0, 1], [0, 0]])
    r = gu[:-1] + jnp.einsum("tij,ti->tj", B, V[1:])
    c = jnp.concatenate([(x0 - X[0])[None], F - X[1:]])
    g = jnp.sum(costs)

    if riccati_kernel:
        dX, dU, dV, K = pallas_riccati.lqr_solve(Q, q, R, r, M, A, B, c)
        return dX, dU, dV, q, r, g, c, K
    tvlqr, rollout = lqr_solvers(limited_memory, linalg, fused_combine)
    K, k, P, p = tvlqr(Q, q, R, r, M, A, B, c[1:])
    dX, dU = rollout(K, k, c[0], A, B, c[1:])
    return dX, dU, optimizers.dual_lqr(dX, P, p), q, r, g, c, K


@partial(jax.jit, static_argnums=(0, 1, 2, 3), static_argnames=("num_alpha", "linalg", "fused_combine", "riccati_kernel"))
def mpc_onepass(cost, dynamics, hessian_approx, limited_memory, reference, parameter, W, x0, X_in, U_in, V_in,
                num_alpha=11, regularization=1e-3, linalg="pallas", fused_combine=False, riccati_kernel=False):
    """Drop-in for optimizers.mpc (same arguments and result, X, U, V): one SQP step with
    compute_search_direction_onepass and optimizers.parallel_filter_line_search."""
    _cost = partial(cost, W, reference)
    _hess = None if hessian_approx is None else partial(hessian_approx, W, reference)
    _dynamics = partial(dynamics, parameter=parameter)
    dX, dU, dV, q, r, g, c, _ = compute_search_direction_onepass(
        _cost, _dynamics, _hess, limited_memory, x0, X_in, U_in, V_in,
        regularization=regularization, linalg=linalg, fused_combine=fused_combine, riccati_kernel=riccati_kernel)
    evaluator = partial(optimizers.model_evaluator_helper, _cost, _dynamics, x0)
    return optimizers.parallel_filter_line_search(evaluator, X_in, U_in, V_in, dX, dU, dV, g, c, q, r,
                                                  num_alpha=num_alpha)
