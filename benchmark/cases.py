"""Simulators where we already know the answer.

The CLEAN ones are correct but written in different ways, so we can check we don't complain about
good code. Each BUGGY one has a single mistake we put there on purpose.
"""
import jax
import jax.numpy as jnp
from sdeverify import SDE

GBM = SDE(["S"], ["mu*S"], [["sigma*S"]], {"mu": 0.15, "sigma": 0.4}, ["S", "mu", "sigma"])
OU = SDE(["x"], ["kappa*(theta - x)"], [["sigma"]], {"kappa": 1.5, "theta": 0.5, "sigma": 0.4}, ["kappa", "sigma"])
CIR = SDE(["r"], ["kappa*(theta - r)"], [["xi*sqrt(r)"]], {"kappa": 1.5, "theta": 0.3, "xi": 0.3},
          ["r", "kappa", "theta", "xi"])
HESTON = SDE(["S", "v"], ["mu*S", "kappa*(theta - v)"],
             [["sqrt(v)*S", "0"], ["xi*rho*sqrt(v)", "xi*sqrt(1 - rho^2)*sqrt(v)"]],
             {"mu": 0.1, "kappa": 1.5, "theta": 0.3, "xi": 0.3, "rho": -0.7}, ["S", "v", "kappa", "theta", "xi"])
MERTON = SDE(["S"], ["(mu - lam*(exp(m + delta^2/2) - 1))*S"], [["sigma*S"]],
             {"mu": 0.1, "sigma": 0.3, "lam": 1.0, "m": -0.2, "delta": 0.3}, ["S", "sigma", "lam", "delta"],
             {"intensity": "lam", "to": ["S*exp(Z)"], "mean": "m", "std": "delta"})
STATES = {"GBM": [[1.0], [1.6]], "OU": [[0.0], [1.2]], "CIR": [[0.2], [0.5]],
          "Heston": [[1.0, 0.25], [1.3, 0.4]], "Merton": [[1.0], [1.5]]}
SPECS = {"GBM": GBM, "OU": OU, "CIR": CIR, "Heston": HESTON, "Merton": MERTON}


def loop(step, key_mode="split"):
    """Turns a one-step function into a full simulator. "reuse" copies a common JAX mistake: same noise every step."""
    def simulate(key, x0, T, steps, p):
        dt = T / steps
        keys = jax.random.split(key, steps) if key_mode == "split" else jnp.stack([key] * steps)
        def body(x, k):
            y = step(x, dt, k, p)
            return y, y
        _, X = jax.lax.scan(body, x0, keys)
        return jnp.concatenate([x0[None], X])
    return simulate


Nrm = jax.random.normal


def gbm(kind):
    def step(x, dt, k, p):
        mu, s, z = p["mu"], p["sigma"], Nrm(k, x.shape)
        dW = jnp.sqrt(dt) * z
        return {
            "euler": lambda: x * (1 + mu * dt + s * dW),
            "exact": lambda: x * jnp.exp((mu - s * s / 2) * dt + s * dW),
            "milstein": lambda: x * (1 + mu * dt + s * dW + s * s / 2 * (dW ** 2 - dt)),
            "heun_fixed": lambda: x * (1 + ((mu - s * s / 2) * dt + s * dW) + ((mu - s * s / 2) * dt + s * dW) ** 2 / 2),
            "no_ito_term": lambda: x * jnp.exp(mu * dt + s * dW),
            "ito_sign": lambda: x * jnp.exp((mu + s * s / 2) * dt + s * dW),
            "ito_no_half": lambda: x * jnp.exp((mu - s * s) * dt + s * dW),
            "heun_stratonovich": lambda: x * (1 + (mu * dt + s * dW) + (mu * dt + s * dW) ** 2 / 2),
            "dt_not_sqrt": lambda: x * (1 + mu * dt + s * dt * z),
            "variance_as_vol": lambda: x * (1 + mu * dt + s * s * dW),
            "additive_noise": lambda: x + mu * x * dt + s * dW,
            "uniform_noise": lambda: x * (1 + mu * dt + s * jnp.sqrt(dt) * jax.random.uniform(k, x.shape, minval=-1, maxval=1)),
        }[kind]()
    return step


def ou(kind):
    def step(x, dt, k, p):
        a, th, s, z = p["kappa"], p["theta"], p["sigma"], Nrm(k, x.shape)
        e = jnp.exp(-a * dt)
        return {
            "euler": lambda: x + a * (th - x) * dt + s * jnp.sqrt(dt) * z,
            "exact": lambda: th + (x - th) * e + s * jnp.sqrt((1 - e * e) / (2 * a)) * z,
            "wrong_sign": lambda: x + a * (x - th) * dt + s * jnp.sqrt(dt) * z,
            "no_theta": lambda: x - a * x * dt + s * jnp.sqrt(dt) * z,
            "theta_not_scaled": lambda: x + (th - a * x) * dt + s * jnp.sqrt(dt) * z,
            "exact_var_no_2": lambda: th + (x - th) * e + s * jnp.sqrt((1 - e * e) / a) * z,
        }[kind]()
    return step


def cir(kind):
    def step(x, dt, k, p):
        a, th, xi, z = p["kappa"], p["theta"], p["xi"], Nrm(k, x.shape)
        v = jnp.maximum(x, 0)
        dr, dW = a * (th - v) * dt, jnp.sqrt(dt) * z
        return {
            "full_truncation": lambda: x + dr + xi * jnp.sqrt(v) * dW,
            "milstein": lambda: jnp.maximum(x + dr + xi * jnp.sqrt(v) * dW + xi ** 2 / 4 * (dW ** 2 - dt), 0),
            "no_sqrt": lambda: x + dr + xi * v * dW,
            "vasicek_noise": lambda: x + dr + xi * dW,
        }[kind]()
    return step


def heston(kind):
    def step(x, dt, k, p):
        S, v = x[:, 0], jnp.maximum(x[:, 1], 0)
        z = Nrm(k, x.shape)
        rho, q = p["rho"], jnp.sqrt(dt)
        z1, z2 = z[:, 0], rho * z[:, 0] + jnp.sqrt(1 - rho ** 2) * z[:, 1]
        if kind == "no_correlation": z2 = z[:, 1]
        if kind == "rho_sign": z2 = -rho * z[:, 0] + jnp.sqrt(1 - rho ** 2) * z[:, 1]
        if kind == "cholesky_no_sqrt": z2 = rho * z[:, 0] + (1 - rho ** 2) * z[:, 1]
        vol = v if kind == "v_as_vol" else jnp.sqrt(v)
        half = 0.0 if kind == "log_no_ito" else 0.5
        S2 = S * (1 + p["mu"] * dt + vol * q * z1) if kind == "euler" else \
            S * jnp.exp((p["mu"] - half * v) * dt + vol * q * z1)
        volv = 1.0 if kind == "volvol_no_sqrt" else jnp.sqrt(v)
        v2 = x[:, 1] + p["kappa"] * (p["theta"] - v) * dt + p["xi"] * volv * q * z2
        return jnp.stack([S2, v2], -1)
    return step


def merton(kind):
    def step(x, dt, k, p):
        k1, k2, k3 = jax.random.split(k, 3)
        m, d, lam, s = p["m"], p["delta"], p["lam"], p["sigma"]
        comp = lam * (jnp.exp(m + d * d / 2) - 1)
        if kind == "no_compensator": comp = 0.0
        if kind == "compensator_no_half_var": comp = lam * (jnp.exp(m) - 1)
        if kind == "compensator_linear": comp = lam * m
        rate = lam if kind == "intensity_no_dt" else lam * dt
        if kind == "bernoulli":
            N = (jax.random.uniform(k1, x.shape) < rate).astype(x.dtype)
        else:
            u = jax.random.uniform(k1, x.shape)          # number of jumps this step, up to 4
            c, t, N = jnp.exp(-rate), jnp.exp(-rate), 0.0
            for j in range(1, 5):
                N, t = N + (u > c), t * rate / j
                c = c + t
        sd = N * d if kind == "jumps_not_independent" else jnp.sqrt(N) * d
        if kind == "jump_var_as_std": sd = jnp.sqrt(N) * d * d
        J = N * m + sd * Nrm(k2, x.shape)
        return x * jnp.exp((p["mu"] - comp - s * s / 2) * dt + s * jnp.sqrt(dt) * Nrm(k3, x.shape) + J)
    return step


def off_by_one(step):
    """Forgets the last step and just repeats the previous value."""
    sim = loop(step)
    def simulate(key, x0, T, steps, p):
        X = sim(key, x0, T, steps, p)
        return X if steps == 1 else jnp.concatenate([X[:-1], X[-2:-1]])
    return simulate


CLEAN = [("GBM", k, loop(gbm(k))) for k in ("euler", "exact", "milstein", "heun_fixed")] + \
        [("OU", k, loop(ou(k))) for k in ("euler", "exact")] + \
        [("CIR", k, loop(cir(k))) for k in ("full_truncation", "milstein")] + \
        [("Heston", k, loop(heston(k))) for k in ("euler", "log_euler")] + \
        [("Merton", k, loop(merton(k))) for k in ("poisson", "bernoulli")]

BUGGY = [("GBM", k, loop(gbm(k))) for k in ("no_ito_term", "ito_sign", "ito_no_half", "heun_stratonovich",
                                             "dt_not_sqrt", "variance_as_vol", "additive_noise", "uniform_noise")] + \
        [("OU", k, loop(ou(k))) for k in ("wrong_sign", "no_theta", "theta_not_scaled", "exact_var_no_2")] + \
        [("CIR", k, loop(cir(k))) for k in ("no_sqrt", "vasicek_noise")] + \
        [("Heston", k, loop(heston(k))) for k in ("no_correlation", "rho_sign", "cholesky_no_sqrt", "v_as_vol",
                                                  "log_no_ito", "volvol_no_sqrt")] + \
        [("Merton", k, loop(merton(k))) for k in ("no_compensator", "compensator_no_half_var", "compensator_linear",
                                                  "intensity_no_dt", "jump_var_as_std", "jumps_not_independent")] + \
        [("GBM", "key_reused", loop(gbm("exact"), "reuse")), ("OU", "key_reused", loop(ou("euler"), "reuse")),
         ("GBM", "off_by_one", off_by_one(gbm("exact"))), ("OU", "off_by_one", off_by_one(ou("euler")))]
