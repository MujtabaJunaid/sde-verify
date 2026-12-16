"""Describes the model you meant to build.

You write down the drift, the noise and (optionally) the jumps:

    dX = drift dt + diffusion dW + jump

Jumps arrive at random with a given intensity, and their size comes from a normal variable Z.
Everything else in the project checks claims or code against this description.
"""
from dataclasses import dataclass, field
import sympy as sp
from .parse import parse


@dataclass
class SDE:
    state: list            # names, e.g. ["S", "v"]
    drift: list            # strings
    diffusion: list        # d rows of k strings, driven by independent Brownian motions
    params: dict           # name -> test value
    positive: list = field(default_factory=list)  # names that are > 0
    jump: dict = None      # {"intensity": str, "to": [str in Z], "mean": str, "std": str}

    def __post_init__(self):
        pos = set(self.positive)
        self.sym = {n: sp.Symbol(n, positive=True) if n in pos else sp.Symbol(n, real=True)
                    for n in [*self.state, *self.params, "t"]}
        self.x = [self.sym[n] for n in self.state]
        self.t = self.sym["t"]
        self.b = [parse(e, self.sym) for e in self.drift]
        self.s = sp.Matrix([[parse(e, self.sym) for e in row] for row in self.diffusion])
        self.a = self.s * self.s.T
        if self.jump:
            self.z = sp.Symbol("Z", real=True)
            ext = {**self.sym, "Z": self.z}
            self.lam = parse(self.jump["intensity"], self.sym)
            self.to = [parse(e, ext) for e in self.jump["to"]]
            self.zm, self.zs = (parse(self.jump[k], self.sym) for k in ("mean", "std"))

    def expect_z(self, f):
        """Averages f over the random jump size Z. Exact, as long as f is made of powers and exponentials of Z."""
        w = sp.Symbol("w", real=True)
        g = sp.expand(sp.expand_log(sp.expand(f), force=True), power_exp=True).subs(self.z, self.zm + self.zs * w)
        out = 0
        for term in sp.Add.make_args(sp.expand(sp.powsimp(sp.expand(g)))):
            coef, dep = term.as_independent(w)
            exps = sp.Integer(0)
            poly = sp.Integer(1)
            for fac in sp.Mul.make_args(dep):
                if isinstance(fac, sp.exp):
                    exps += fac.args[0]
                else:
                    poly *= fac
            c = sp.diff(exps, w)
            if c.has(w) or not poly.is_polynomial(w):
                raise NotImplementedError(f"cannot average over the jump size: {term}")
            c0 = exps.subs(w, 0)
            # Standard trick: an exponential inside a normal average just shifts the mean by c.
            p = sp.Poly(poly.subs(w, w + c), w)
            mom = sum(k * (sp.factorial2(n - 1) if n else 1) for (n,), k in p.terms() if n % 2 == 0)
            out += coef * mom * sp.exp(c0 + c ** 2 / 2)
        return out

    def generator(self, f):
        """How fast f(X) changes on average, right now.

        This is Ito's lemma without the dW part: time change, plus drift, plus half the
        curvature times the variance, plus the average effect of a jump.
        """
        d = range(len(self.x))
        out = sp.diff(f, self.t) + sum(self.b[i] * sp.diff(f, self.x[i]) for i in d)
        out += sum(self.a[i, j] * sp.diff(f, self.x[i], self.x[j]) for i in d for j in d) / 2
        if self.jump:
            moved = f.subs(dict(zip(self.x, self.to)), simultaneous=True)
            out += self.lam * (self.expect_z(moved) - f)
        return out
