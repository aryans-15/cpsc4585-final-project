import arviz as az
import numpy as np
import pymc as pm


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def diagnostics(trace, names):
    summary = az.summary(trace, var_names=names)
    return {
        "rhat": float(summary.r_hat.astype(float).max()),
        "divergences": int(trace.sample_stats["diverging"].sum()),
    }


def fit_predict(spec, data, train, vocabulary, test, words, t, config, seed):
    """Hierarchical logistic regression with a random intercept per word; returns draws x words probabilities."""
    features = spec["features"]
    shifts = spec.get("word_shifts", [])
    priors = config["priors"]
    n_words = len(vocabulary)
    w = train.w.to_numpy()

    X = np.array(train[features], dtype=float)
    X_test = np.column_stack([test[name] for name in features])
    if "peers" in features:
        column = features.index("peers")
        center = train.peers.mean()
        X[:, column] = np.nan_to_num(X[:, column] - center)
        X_test[:, column] = np.nan_to_num(X_test[:, column] - center)

    if "history" in spec:
        length = config["history_length"]
        soft = spec["history"] == "soft"
        source = "said" if soft else spec["history"]
        train_at, test_at = (w, train.m.to_numpy()), (words, np.full(len(words), t))
        past = data.history(source, vocabulary, *train_at, length)
        past_test = data.history(source, vocabulary, *test_at, length)
        if soft:
            near = np.nan_to_num(data.history("cosine", vocabulary, *train_at, length))
            near_test = np.nan_to_num(data.history("cosine", vocabulary, *test_at, length))
        mask = (~np.isnan(past)).astype(float)

    chair = data.chair[train.m]
    projections = data.projections[train.m]
    names = ["mu", "sigma", "beta"]

    with pm.Model():
        mu = pm.Normal("mu", 0, priors["mu_sd"])
        sigma = pm.HalfNormal("sigma", priors["sigma_sd"])
        u = pm.Normal("u", 0, 1, shape=n_words)
        alpha = pm.Deterministic("alpha", mu + sigma * u)
        beta = pm.Normal("beta", 0, priors["beta_sd"], shape=len(features))
        if "history" in spec:
            decay = pm.Beta("lam", 2, 2)
            history_weight = pm.Normal("b_h", 0, priors["beta_sd"])
            weights = (decay ** np.arange(length))[None, :] * mask
            values = np.nan_to_num(past)
            if soft:
                # partial credit for close language; tau -> 0 recovers the exact-match history
                tau = pm.HalfNormal("tau", priors["soft_tau_sd"])
                values = pm.math.maximum(values, pm.math.exp(-(1 - near) / tau))
                names.append("tau")
            average = (weights * values).sum(1) / weights.sum(1)
            eta = alpha[w] + history_weight * average + pm.math.dot(X, beta)
            names += ["lam", "b_h"]
        else:
            eta = alpha[w] + pm.math.dot(X, beta)
        if "chair" in shifts:
            mu_d = pm.Normal("mu_d", 0, 1)
            sigma_d = pm.HalfNormal("sigma_d", 1)
            v = pm.Normal("v", 0, 1, shape=n_words)
            delta = pm.Deterministic("delta", mu_d + sigma_d * v)
            eta = eta + delta[w] * chair
            names += ["mu_d", "sigma_d"]
        if "projections" in shifts:
            mu_g = pm.Normal("mu_g", 0, 1)
            sigma_g = pm.HalfNormal("sigma_g", 1)
            v2 = pm.Normal("v2", 0, 1, shape=n_words)
            gamma = pm.Deterministic("g", mu_g + sigma_g * v2)
            eta = eta + gamma[w] * projections
            names += ["mu_g", "sigma_g"]
        pm.Bernoulli("y", logit_p=eta, observed=train.y.to_numpy(int))
        trace = pm.sample(random_seed=seed, progressbar=False, **config["sampler"])

    def draws(name):
        return trace.posterior[name].stack(draw_index=("chain", "draw")).transpose("draw_index", ...).values

    eta = draws("alpha")[:, words] + draws("beta") @ X_test.T
    if "history" in spec:
        weights = draws("lam")[:, None, None] ** np.arange(length) * (~np.isnan(past_test))
        values = np.nan_to_num(past_test)
        if soft:
            values = np.maximum(values, np.exp(-(1 - near_test) / draws("tau")[:, None, None]))
        average = (weights * values).sum(-1) / weights.sum(-1)
        eta += draws("b_h")[:, None] * average
    if "chair" in shifts:
        eta += draws("delta")[:, words] * data.chair[t]
    if "projections" in shifts:
        eta += draws("g")[:, words] * data.projections[t]
    return sigmoid(eta), diagnostics(trace, names)
