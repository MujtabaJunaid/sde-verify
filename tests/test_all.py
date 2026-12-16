import numpy as np
import pytest
from benchmark import cases
from sdeverify import SDE, check_causal, check_ito, check_pde, check_terminal, verify
from sdeverify.parse import parse

GBM, HES, MER = cases.GBM, cases.HESTON, cases.MERTON
BS = SDE(["S"], ["r*S"], [["sigma*S"]], {"r": .05, "sigma": .2, "K": 1, "T": 1}, ["S", "sigma", "K", "r", "T"])
D1 = "(log(S/K) + (r + sigma^2/2)*(T - t))/(sigma*sqrt(T - t))"
CALL = f"S*N({D1}) - K*exp(-r*(T - t))*N({D1} - sigma*sqrt(T - t))"


@pytest.mark.parametrize("sde,f,drift,diff,ok", [
    (GBM, "log(S)", "mu - sigma^2/2", ["sigma"], True),
    (GBM, "log(S)", "mu", ["sigma"], False),                             # forgot the Ito term
    (GBM, "S^2", "(2*mu + sigma^2)*S^2", ["2*sigma*S^2"], True),
    (GBM, "S^2", "2*mu*S^2", ["2*sigma*S^2"], False),
    (GBM, "1/S", "(sigma^2 - mu)/S", ["-sigma/S"], True),
    (GBM, "1/S", "(sigma^2 - mu)/S", ["sigma/S"], False),                # wrong sign on dW
    (cases.OU, "x^2", "2*kappa*x*(theta - x) + sigma^2", ["2*sigma*x"], True),
    (HES, "log(S)", "mu - v/2", ["sqrt(v)", "0"], True),
    (HES, "S*v", "mu*S*v + S*kappa*(theta - v)", ["S*v^(3/2) + S*xi*rho*sqrt(v)", "S*xi*sqrt(1-rho^2)*sqrt(v)"], False),
    (HES, "S*v", "mu*S*v + S*kappa*(theta - v) + rho*xi*S*v",
     ["S*v^(3/2) + S*xi*rho*sqrt(v)", "S*xi*sqrt(1-rho^2)*sqrt(v)"], True),
])
def test_ito(sde, f, drift, diff, ok):
    v = check_ito(sde, f, drift, diff)
    assert v.status != "ERROR" and v.ok == ok, v


def test_black_scholes():
    assert check_pde(BS, CALL, "r").ok
    assert check_pde(BS, CALL.replace("sigma^2/2", "sigma^2"), "r").status == "REFUTED"
    assert check_pde(BS, CALL, "0").status == "REFUTED"


def test_jump_compensator():
    # With the jump correction in place, S should grow at exactly mu on average.
    assert check_pde(MER, "S*exp(-mu*t)").ok
    assert check_pde(MER, "log(S)", "0").status == "REFUTED"


def test_terminal():
    assert check_terminal(BS, "S - K*exp(-r*(T - t))", "S - K", "T").ok


@pytest.mark.parametrize("bad", ["__import__('os').system('id')", "S.__class__", "q + 1", "S if 1 else 2", "exp(", "lambda: 1"])
def test_parser_refuses(bad):
    with pytest.raises(ValueError):
        parse(bad, GBM.sym)
    assert check_ito(GBM, bad, "0", ["0"]).status == "ERROR"


def test_crashing_simulator_is_not_a_pass():
    r = verify(GBM, lambda *a: 1 / 0, [[1.0]])
    assert not r.ok and "ZeroDivision" in r.error


def px():
    return np.exp(np.cumsum(np.random.default_rng(0).normal(0, .01, (400, 1)), 0))


def roll(p, n=20):
    c = np.cumsum(np.insert(p[:, 0], 0, 0))
    out = np.full(len(p), np.nan)
    out[n - 1:] = (c[n:] - c[:-n]) / n
    return out


@pytest.mark.parametrize("sig,ok", [
    (lambda p: np.sign(p[:, 0] - roll(p)), True),
    (lambda p: np.r_[0, np.diff(p[:, 0])], True),
    (lambda p: np.sign(np.r_[np.diff(p[:, 0]), 0]), False),              # trades on tomorrow's move
    (lambda p: (p[:, 0] - p.mean()) / p.std(), False),                   # full-sample z-score
    (lambda p: p[:, 0] / p.max(), False),
])
def test_causal(sig, ok):
    assert check_causal(sig, px())[0] == ok
