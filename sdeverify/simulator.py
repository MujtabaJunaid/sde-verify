"""Checks whether a simulator really follows the model it claims to follow.

We don't read the code. We run it and look at what comes out. The idea: if the paths are right,
then once you subtract the drift the model predicts, what's left should be pure noise of the size
the model predicts. Nothing in it should be predictable from the past. (In textbooks this is the
Stroock-Varadhan martingale problem.) So we need no known answer and no trusted simulator to
compare with.

There are two kinds of check:
  local  Take one small step from a few chosen points. Is the average move right? The spread?
         The way two assets move together? For jump models we also look at the rare big moves.
  path   Run many steps. Do the moves stay independent of earlier ones? This catches bugs one
         step can't show, like using the same random key every time.

Every simulator is a little off because its steps aren't infinitely small, and that's not a bug.
So we run each check at two step sizes and cancel that error out. The catch is that a real bug
which also fades away with smaller steps will slip past us.

Your simulator should look like this:
  simulate(key, x0, T, steps, params) -> array of shape (steps + 1, n, d), where x0 is (n, d)
"""
from dataclasses import dataclass, field
from functools import partial
from itertools import combinations_with_replacement as pairs
import jax
import jax.numpy as jnp
import numpy as np
import sympy as sp
from scipy.stats import norm


@dataclass
class Report:
    ok: bool
    failures: list = field(default_factory=list)   # (z, name, measured, expected)
    tests: int = 0
    error: str = ""


def _fns(sde, kmax):
    """Builds the things we measure (moves, products of moves) and what the model says they should average to."""
    c = [sp.Symbol(f"c_{n}", real=True) for n in sde.state]
    names, f, Lf = [], [], []
    d = len(sde.x)
    todo = [(i,) for i in range(d)] + list(pairs(range(d), 2)) + [(i,) * k for k in range(3, kmax + 1) for i in range(d)]
    for idx in todo:
        g = sp.prod([sde.x[i] - c[i] for i in idx])
        names.append("*".join("d" + sde.state[i] for i in idx))
        f.append(g)
        Lf.append(sde.generator(sp.expand(g)))
    args = [sde.x, c, [sde.sym[p] for p in sde.params]]
    comp = lambda e: sp.lambdify(args, e, modules="jax")
    pack = lambda fn: lambda x, c0, p: jnp.stack([jnp.broadcast_to(v, x.shape[:-1]) for v in fn(
        [x[..., i] for i in range(d)], [c0[..., i] for i in range(d)], p)], -1)
    return names, pack(comp(f)), pack(comp(Lf))


def verify(sde, simulate, states, seed=0, n=2 ** 18, batches=8, h=0.04, T=1.0, steps=32,
           path_batches=8, path_n=2 ** 15, alpha=1e-3, tol=0.01):
    p = {k: float(v) for k, v in sde.params.items()}
    pv = list(p.values())
    names, f, Lf = _fns(sde, 4 if sde.jump else 2)
    d = len(sde.x)
    up = [(i, j) for i, j in pairs(range(d), 2)]

    @partial(jax.jit, static_argnums=2)
    def local(key, x, hh):
        x0 = jnp.broadcast_to(x, (n, d))
        out = simulate(key, x0, hh, 1, p)
        g = f(out[-1], x0, pv) / hh
        return g.mean(0), (g ** 2).mean(0)

    @partial(jax.jit, static_argnums=2)
    def path(key, x, m):
        """Takes each move, removes the predicted average and divides by the predicted size.

        An earlier version used the raw moves. When a buggy simulator blew up, the huge values
        drowned the signal and the bug got through, so we scale every step instead.
        """
        dt = T / m
        X = simulate(key, jnp.broadcast_to(x, (path_n, d)), T, m, p)
        L = Lf(X[:-1], X[:-1], pv)                               # what the model predicts: drift first, then covariance
        var = L[..., jnp.array([d + up.index((i, i)) for i in range(d)])]
        live = var > 0.05 * var[:1]                              # skip spots with almost no noise, we would divide by ~0
        e = jnp.where(live, (X[1:] - X[:-1] - L[..., :d] * dt) / jnp.sqrt(jnp.where(live, var, 1.0) * dt), 0.0)
        A, B = (h_.sum(0) / jnp.sqrt(m / 2) for h_ in (e[:m // 2], e[m // 2:]))
        g = [(A + B) / jnp.sqrt(2.0)]                                                   # is the average move right?
        g += [A[:, i:i + 1] * B for i in range(d)]                                      # does the first half predict the second?
        g += [(e[:-1, :, i:i + 1] * e[1:]).sum(0) / jnp.sqrt(m) for i in range(d)]      # does one step predict the next?
        for k, (i, j) in enumerate(up):                                                 # is the spread right?
            on = live[..., i] & live[..., j]
            rho = L[..., d + k] / jnp.sqrt(jnp.where(on, var[..., i] * var[..., j], 1.0))
            g.append(jnp.where(on, e[..., i] * e[..., j] - rho, 0.0).mean(0)[:, None])
        g += [jnp.where(live[k], e[k] ** 2 - 1, 0.0) for k in (0, -1)]                  # are the first and last steps normal?
        g = jnp.concatenate(g, -1)
        return g.mean(0), (g ** 2).mean(0)

    pnames = [f"path drift {a}" for a in sde.state] + [f"path memory {a}->{b}" for a in sde.state for b in sde.state] \
        + [f"path neighbour memory {a}->{b}" for a in sde.state for b in sde.state] \
        + [f"path cov {sde.state[i]},{sde.state[j]}" for i, j in up] \
        + [f"path {w} step size {a}" for w in ("first", "last") for a in sde.state]

    def estimate(fn, key, x, coarse, fine, reps):
        res = []
        for k, arg in zip(jax.random.split(key), (coarse, fine)):
            r = [fn(kk, x, arg) for kk in jax.random.split(k, reps)]
            m, s = np.mean([a[0] for a in r], 0, dtype=float), np.mean([a[1] for a in r], 0, dtype=float)
            res.append((m, np.sqrt(np.maximum(s - m ** 2, 0) / (reps * (n if fn is local else path_n)))))
        (m1, s1), (m2, s2) = res
        return 2 * m2 - m1, np.sqrt(4 * s2 ** 2 + s1 ** 2), np.abs(m2 - m1)

    if any(e.has(sde.t) for e in [*sde.b, *sde.s]):
        raise NotImplementedError("time-dependent coefficients are not supported yet")
    rows = []
    try:
        for si, x in enumerate(np.atleast_2d(np.array(states, dtype=np.float32))):
            k1, k2 = jax.random.split(jax.random.PRNGKey(seed * 1000 + si))
            x = jnp.array(x)
            want = np.array(Lf(x[None], x[None], pv)[0], dtype=float)
            got, se, gap = estimate(local, k1, x, h, h / 2, batches)
            size = np.maximum(np.abs(want), np.abs(want).max() * 0.05)
            rows += [(f"local {nm} at {np.round(np.array(x), 3).tolist()}", g, w, s, b, z) for nm, g, w, s, b, z in
                     zip(names, got, want, se, gap, size)]
            got, se, gap = estimate(path, k2, x, steps, 2 * steps, path_batches)
            rows += [(f"{a} from {np.round(np.array(x), 3).tolist()}", g, 0.0, s, b, 1.0)
                     for a, g, s, b in zip(pnames, got, se, gap)]
    except Exception as e:          # if the simulator crashes, that is a fail, never a pass
        return Report(False, error=f"{type(e).__name__}: {str(e)[:150]}")
    crit = norm.isf(alpha / 2 / len(rows))
    bad = []
    for name, g, w, s, gap, size in rows:
        if not np.isfinite([g, s]).all():
            bad.append((np.inf, name, g, w))
        elif abs(g - w) > crit * s + 0.25 * gap + tol * size:
            bad.append((abs(g - w) / max(s, 1e-12), name, g, w))
    return Report(not bad, sorted(bad, key=lambda r: -r[0]), len(rows))
