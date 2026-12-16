"""A second set of models and bugs, written after the checker was finished.

The first time we ran it, the checker caught 13 of 15 (see results/checker/holdout_first_run.txt). Both
misses were simulators that use each random key twice. We then added the "neighbour memory" check,
so this set is no longer a fair surprise test. A new one is needed for the paper.
"""
import jax
import jax.numpy as jnp
from sdeverify import SDE
from .cases import loop, Nrm

TWO = SDE(["A", "B"], ["mu*A", "mu*B"], [["s1*A", "0"], ["s2*rho*B", "s2*sqrt(1 - rho^2)*B"]],
          {"mu": 0.1, "s1": 0.3, "s2": 0.5, "rho": 0.6}, ["A", "B", "s1", "s2"])
CEV = SDE(["S"], ["mu*S"], [["sigma*S^beta"]], {"mu": 0.1, "sigma": 0.3, "beta": 0.7}, ["S", "sigma", "beta"])
VJ = SDE(["x"], ["kappa*(theta - x)"], [["sigma"]],
         {"kappa": 1.0, "theta": 0.2, "sigma": 0.3, "lam": 2.0, "m": 0.1, "delta": 0.2}, ["kappa", "sigma", "lam", "delta"],
         {"intensity": "lam", "to": ["x + Z"], "mean": "m", "std": "delta"})
SPECS = {"TwoAsset": TWO, "CEV": CEV, "VasicekJump": VJ}
STATES = {"TwoAsset": [[1.0, 1.0], [1.4, 0.8]], "CEV": [[1.0], [1.5]], "VasicekJump": [[0.0], [0.6]]}


def two(kind):
    def step(x, dt, k, p):
        z = Nrm(k, x.shape)
        r = p["rho"]
        zb = r * z[:, 0] + jnp.sqrt(1 - r * r) * z[:, 1]
        if kind == "corr_squared": zb = r * r * z[:, 0] + jnp.sqrt(1 - r ** 4) * z[:, 1]
        if kind == "same_noise": zb = z[:, 0]
        s1, s2 = (p["s2"], p["s1"]) if kind == "vols_swapped" else (p["s1"], p["s2"])
        c1, c2 = s1 ** 2 / 2, s2 ** 2 / 2
        if kind == "cross_ito": c2 = r * s1 * s2 / 2
        q = jnp.sqrt(dt)
        return x * jnp.exp(jnp.stack([(p["mu"] - c1) * dt + s1 * q * z[:, 0], (p["mu"] - c2) * dt + s2 * q * zb], -1))
    return step


def cev(kind):
    def step(x, dt, k, p):
        v, b, q = jnp.maximum(x, 1e-6), p["beta"], jnp.sqrt(dt) * Nrm(k, x.shape)
        e = {"beta_halved": b / 2, "beta_minus_1": b - 1}.get(kind, b)
        out = x + p["mu"] * x * dt + p["sigma"] * v ** e * q
        if kind == "milstein":
            out = out + p["sigma"] ** 2 * b * v ** (2 * b - 1) / 2 * (q * q - dt)
        if kind == "milstein_no_dt":       # forgets the "- dt" in the Milstein correction
            out = out + p["sigma"] ** 2 * b * v ** (2 * b - 1) / 2 * q * q
        if kind == "abs_noise":
            out = x + p["mu"] * x * dt + p["sigma"] * v ** b * jnp.abs(q)
        return out
    return step


def vj(kind):
    def step(x, dt, k, p):
        k1, k2, k3 = jax.random.split(k, 3)
        if kind == "shared_key": k3 = k2                     # jump size and diffusion share one key
        lam = p["lam"] * dt
        N = (jax.random.uniform(k1, x.shape) < 1 - jnp.exp(-lam)).astype(x.dtype)
        J = p["m"] + p["delta"] * Nrm(k2, x.shape)
        if kind == "jump_mean_only": J = p["m"]
        if kind == "multiplicative": J = x * (jnp.exp(J) - 1)
        comp = p["lam"] * p["m"] * dt if kind == "extra_compensator" else 0.0
        if kind == "one_jump_for_all": N = N[:1]             # every path jumps together
        return x + p["kappa"] * (p["theta"] - x) * dt - comp + p["sigma"] * jnp.sqrt(dt) * Nrm(k3, x.shape) + N * J
    return step


def key_used_twice(step):
    """Uses every random key twice, so steps come in identical pairs."""
    def simulate(key, x0, T, steps, p):
        dt, X = T / steps, [x0]
        for i in range(steps):
            X.append(step(X[-1], dt, jax.random.fold_in(key, i // 2), p))
        return jnp.stack(X)
    return simulate


CLEAN = [("TwoAsset", "log_euler", loop(two("ok"))), ("CEV", "euler", loop(cev("ok"))),
         ("CEV", "milstein", loop(cev("milstein"))), ("VasicekJump", "euler", loop(vj("ok")))]
BUGGY = [("TwoAsset", k, loop(two(k))) for k in ("corr_squared", "same_noise", "vols_swapped", "cross_ito")] + \
        [("CEV", k, loop(cev(k))) for k in ("beta_halved", "beta_minus_1", "milstein_no_dt", "abs_noise")] + \
        [("VasicekJump", k, loop(vj(k))) for k in ("jump_mean_only", "multiplicative", "extra_compensator",
                                                   "shared_key", "one_jump_for_all")] + \
        [("TwoAsset", "key_used_twice", key_used_twice(two("ok"))), ("CEV", "key_used_twice", key_used_twice(cev("ok")))]
