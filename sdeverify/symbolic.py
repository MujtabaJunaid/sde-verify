"""Checks formulas someone derived from a model, like "log(S) has drift mu - sigma^2/2".

You get one of four answers:
  SYMBOLIC  SymPy simplified the difference to exactly zero.
  NUMERIC   SymPy couldn't simplify it, but it is zero at 25 random points to 30 digits.
            That's strong evidence, not a proof.
  REFUTED   The formula is wrong, and here are numbers that show it.
  ERROR     We couldn't read or evaluate the formula. This never counts as a pass.
"""
from dataclasses import dataclass
import random
import sympy as sp
from .parse import parse


@dataclass
class Verdict:
    status: str
    detail: str = ""

    @property
    def ok(self):
        return self.status in ("SYMBOLIC", "NUMERIC")


def is_zero(expr, seed=0):
    rng = random.Random(seed)
    free = sorted(expr.free_symbols, key=str)
    good = 0
    for _ in range(100):
        pt = {s: sp.Rational(rng.randint(5, 95), 100) * (1 if s.is_positive or rng.random() < .5 else -1)
              for s in free}
        val = sp.N(expr.subs(pt), 30)
        if not val.is_number or val.has(sp.nan, sp.zoo, sp.oo) or abs(sp.im(val)) > 1e-20:
            continue
        if abs(val) > 1e-18:
            return Verdict("REFUTED", "off by %.4g at %s" % (float(sp.re(val)), {str(k): float(v) for k, v in pt.items()}))
        good += 1
        if good == 25:
            break
    if good < 25:
        return Verdict("ERROR", f"only {good} usable test points")
    if sp.simplify(expr) == 0:
        return Verdict("SYMBOLIC")
    return Verdict("NUMERIC")


def _guard(fn):
    def run(*a, **k):
        try:
            return fn(*a, **k)
        except (ValueError, NotImplementedError, TypeError, ZeroDivisionError) as e:
            return Verdict("ERROR", str(e))
    return run


@_guard
def check_ito(sde, f, drift, diffusion):
    """Is this really the drift and noise of f(X)? Only for models without jumps."""
    if sde.jump:
        raise NotImplementedError("check_ito is for continuous SDEs")
    f, drift = parse(f, sde.sym), parse(drift, sde.sym)
    v = is_zero(sde.generator(f) - drift)
    if not v.ok:
        return Verdict(v.status, "drift: " + v.detail)
    out = v
    for k, claim in enumerate(diffusion):
        true = sum(sde.s[i, k] * sp.diff(f, sde.x[i]) for i in range(len(sde.x)))
        v = is_zero(true - parse(claim, sde.sym))
        if not v.ok:
            return Verdict(v.status, f"dW{k + 1} term: " + v.detail)
        out = v if v.status == "NUMERIC" else out
    return out


@_guard
def check_pde(sde, u, rate="0"):
    """Does this price formula grow at `rate` on average, the way the pricing equation says it must?"""
    u = parse(u, sde.sym)
    return is_zero(sde.generator(u) - parse(rate, sde.sym) * u)


@_guard
def check_terminal(sde, u, payoff, at):
    """Does the price formula equal the payoff at maturity? `at` is the name of the maturity parameter."""
    u = parse(u, sde.sym).subs(sde.t, sde.sym[at])
    return is_zero(u - parse(payoff, sde.sym))
