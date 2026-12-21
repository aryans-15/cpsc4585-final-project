import numpy as np
import pymc as pm
import pytensor.tensor as pt

from src.models import diagnostics, sigmoid

FEATURES = ["chair", "said_last", "statement_last", "statement"]


def log_sum_exp(x, axis):
    peak = x.max(axis=axis, keepdims=True)
    return (peak + np.log(np.exp(x - peak).sum(axis=axis, keepdims=True))).squeeze(axis)


def fit_predict(train, n_words, test, words, config, seed):
    """M2 plus a two-state hidden Markov chain shared by all words; returns draws x words probabilities."""
    priors = config["priors"]
    X = train[FEATURES].to_numpy(float)
    X_test = np.column_stack([test[name] for name in FEATURES])
    w = train.w.to_numpy()
    y = train.y.to_numpy(float)
    meeting = (train.m - train.m.min()).to_numpy()
    n_meetings = meeting.max() + 1
    onehot = np.eye(n_meetings)[meeting].T
    anchor = int(train.groupby("w").y.mean().idxmax())

    with pm.Model():
        mu = pm.Normal("mu", 0, priors["mu_sd"])
        sigma = pm.HalfNormal("sigma", priors["sigma_sd"])
        u = pm.Normal("u", 0, 1, shape=n_words)
        alpha = mu + sigma * u
        beta = pm.Normal("beta", 0, priors["beta_sd"], shape=len(FEATURES))
        tau = pm.HalfNormal("tau", priors["hmm_tau_sd"])
        v = pm.Normal("v", 0, 1, shape=n_words)
        # the most frequent word has a positive shift, which tells the two states apart
        free = np.ones(n_words)
        free[anchor] = 0
        d = pm.Deterministic("d", tau * pt.switch(pt.constant(free), v, pt.abs(v)))
        stay = pm.Beta("stay", 2, 1, shape=2)
        # only persistent chains; otherwise the posterior is bimodal
        pm.Potential("persistence", pt.switch(pt.ge(stay[0] + stay[1], 1.0), 0.0, -np.inf))

        base = alpha[w] + pt.dot(X, beta)
        emissions = []
        for sign in (-1.0, 1.0):
            eta = base + sign * 0.5 * d[w]
            likelihood = -pt.constant(y) * pt.softplus(-eta) - (1 - pt.constant(y)) * pt.softplus(eta)
            emissions.append(pt.dot(pt.constant(onehot), likelihood))
        emissions = pt.stack(emissions, axis=1)
        log_transition = pt.log(pt.stack([
            pt.stack([stay[0], 1 - stay[0]]),
            pt.stack([1 - stay[1], stay[1]]),
        ]))
        forward = np.log([0.5, 0.5]) + emissions[0]
        for t in range(1, n_meetings):
            forward = emissions[t] + pt.logsumexp(forward[:, None] + log_transition, axis=0)
        pm.Potential("hmm_likelihood", pt.logsumexp(forward))
        trace = pm.sample(random_seed=seed, progressbar=False, **config["hmm_sampler"])
    check = diagnostics(trace, ["mu", "sigma", "beta", "tau"])

    def draws(name):
        stacked = trace.posterior[name].stack(draw_index=("chain", "draw")).transpose("draw_index", ...)
        return stacked.values[::6]

    mu, sigma, u, beta, d, stay = [draws(name) for name in ["mu", "sigma", "u", "beta", "d", "stay"]]
    alpha = mu[:, None] + sigma[:, None] * u
    base = alpha[:, w] + beta @ X.T
    emissions = np.zeros((len(mu), n_meetings, 2))
    for state, sign in enumerate((-1.0, 1.0)):
        eta = base + sign * 0.5 * d[:, w]
        likelihood = -y * np.logaddexp(0, -eta) - (1 - y) * np.logaddexp(0, eta)
        emissions[:, :, state] = likelihood @ onehot.T
    transition = np.stack([
        np.stack([stay[:, 0], 1 - stay[:, 0]], -1),
        np.stack([1 - stay[:, 1], stay[:, 1]], -1),
    ], -2)
    forward = np.log([0.5, 0.5]) + emissions[:, 0]
    for t in range(1, n_meetings):
        forward = emissions[:, t] + log_sum_exp(forward[:, :, None] + np.log(transition), axis=1)
    filtered = np.exp(forward - log_sum_exp(forward, axis=1)[:, None])
    next_state = np.einsum("sz,szk->sk", filtered, transition)

    test_eta = alpha[:, words] + beta @ X_test.T
    by_state = np.stack([sigmoid(test_eta + sign * 0.5 * d[:, words]) for sign in (-1.0, 1.0)], 1)
    probabilities = np.einsum("sz,szn->sn", next_state, by_state)

    # for the predictive check: all words in one replicate share one sampled state
    rng = np.random.default_rng(seed)
    state = (rng.random(len(mu)) < next_state[:, 1]).astype(int)
    simulated = rng.random(probabilities.shape) < by_state[np.arange(len(mu)), state]
    return probabilities, simulated, check
