"""Runs the experiments.

  python -m benchmark.run main         the first set of bugs
  python -m benchmark.run holdout      the second set
  python -m benchmark.run alarms       how often do we complain about correct code?
  python -m benchmark.run sensitivity  how small a mistake can we still catch?
"""
import sys
import jax
import jax.numpy as jnp
import numpy as np
from sdeverify import verify
from . import cases, holdout

REF = {(s): f for s, _, f in reversed(cases.CLEAN + holdout.CLEAN)}


def baseline(spec, sim, states, use_std):
    """What most people do: compare the final average (and spread) with a simulator they trust."""
    p, n = {k: float(v) for k, v in spec.params.items()}, 2 ** 18
    def stats(f, key, x):
        X = f(key, jnp.broadcast_to(jnp.array(x), (n, len(x))), 1.0, 64, p)[-1]
        return np.array(X.mean(0)), np.array(X.std(0))
    name = next(k for m in (cases, holdout) for k, v in m.SPECS.items() if v is spec)
    for i, x in enumerate(states):
        (m1, s1), (m0, s0) = stats(sim, jax.random.PRNGKey(i), x), stats(REF[name], jax.random.PRNGKey(99 + i), x)
        if not np.isfinite([*m1, *s1]).all(): return False
        if (abs(m1 - m0) > 4 * np.hypot(s1, s0) / n ** .5 + .01 * abs(m0)).any(): return False
        if use_std and (abs(s1 - s0) > .03 * s0).any(): return False
    return True


def table(mod):
    tot = {}
    for lab, L in (("clean", mod.CLEAN), ("buggy", mod.BUGGY)):
        for s, k, f in L:
            r = verify(mod.SPECS[s], f, mod.STATES[s])
            row = [not r.ok, not baseline(mod.SPECS[s], f, mod.STATES[s], False), not baseline(mod.SPECS[s], f, mod.STATES[s], True)]
            why = r.error or (r.failures[0][1].split(" from")[0].split(" at")[0] if r.failures else "")
            print(f"{lab:6}{s:13}{k:26}" + "".join(f"{'FLAG' if v else 'pass':8}" for v in row) + why, flush=True)
            tot[lab] = np.add(tot.get(lab, 0), [*row, 1])
    for lab, v in tot.items():
        print(f"{lab}: flagged by verifier {v[0]}/{v[3]}, terminal mean {v[1]}/{v[3]}, mean+std {v[2]}/{v[3]}")


def alarms(seeds=12):
    bad = tot = 0
    for mod in (cases, holdout):
        for s, k, f in mod.CLEAN:
            for seed in range(1, seeds + 1):
                r = verify(mod.SPECS[s], f, mod.STATES[s], seed=seed)
                tot += 1; bad += not r.ok
                if not r.ok: print("false alarm", s, k, seed, r.failures[:1], flush=True)
    print(f"false alarms: {bad}/{tot}")


def sensitivity(seeds=10):
    for name in ("sigma", "mu"):
        for rel in (.005, .01, .02, .05, .1, .2, .4):
            f = cases.loop(lambda x, dt, k, p: cases.gbm("exact")(x, dt, k, {**p, name: p[name] * (1 + rel)}))
            hit = sum(not verify(cases.GBM, f, cases.STATES["GBM"], seed=i).ok for i in range(seeds))
            print(f"GBM {name} wrong by {rel:.1%}: caught {hit}/{seeds}", flush=True)


if __name__ == "__main__":
    {"main": lambda: table(cases), "holdout": lambda: table(holdout), "alarms": alarms, "sensitivity": sensitivity}[sys.argv[1]]()
