"""Blend members using OOF probabilities only: per-member temperature, then non-negative weights (log-prob space)."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax


def _nll(logp, y):
    return -logp[np.arange(len(y)), y].mean()


def fit_temperature(probs, y) -> float:
    lp = np.log(np.clip(probs, 1e-9, 1))
    r = minimize(lambda t: _nll(log_softmax(lp / t[0], 1), y), [1.0], bounds=[(0.2, 20)])
    return float(r.x[0])


def fit_weights(members, y):
    """members: list of (n,18) probs on the same rows. Returns (temps, weights)."""
    temps = [fit_temperature(p, y) for p in members]
    lps = [log_softmax(np.log(np.clip(p, 1e-9, 1)) / t, 1) for p, t in zip(members, temps)]

    def loss(w):
        w = softmax(w)
        return _nll(log_softmax(sum(wi * lp for wi, lp in zip(w, lps)), 1), y)

    r = minimize(loss, np.zeros(len(members)), method="Nelder-Mead", options={"maxiter": 400})
    return temps, softmax(r.x)


def apply(members, temps, weights):
    lp = sum(w * log_softmax(np.log(np.clip(p, 1e-9, 1)) / t, 1) for p, t, w in zip(members, temps, weights))
    return softmax(lp, 1)
