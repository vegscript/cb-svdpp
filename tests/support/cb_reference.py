"""Small independent Float64 oracle. Work directly from the individual history."""

import numpy as np


def loss_and_gradient(model, u, i, rating, *, implicit_labels=None):
    cfg = model.config
    a, b = cfg.alpha, 1 - cfg.alpha
    x, w = model.user_clusters[u], model.item_clusters[i]
    items = model.user_histories.items_for_user(u)
    groups = (model.item_clusters if implicit_labels is None else implicit_labels)[items]
    weight = 1 / np.sqrt(len(items)) if len(items) else 0
    q = b * model.item_factors[i] + a * model.item_cluster_factors[w]
    z = b * model.user_factors[u] + a * model.user_cluster_factors[x]
    for j, g in zip(items, groups, strict=True):
        z += weight * (b * model.implicit_factors[j] + a * model.implicit_cluster_factors[g])
    residual = model.global_mean + model.user_bias[u] + model.item_bias[i] + q @ z - rating
    loss = residual**2 / 2
    gradient = {}

    def add(name, row, jacobian, penalty):
        nonlocal loss
        value = getattr(model, name)[row]
        loss += penalty * np.sum(value**2) / 2
        gradient[name, row] = residual * jacobian + penalty * value

    add("user_bias", u, 1, cfg.lambda_b)
    add("item_bias", i, 1, cfg.lambda_b)
    add("user_factors", u, b * q, cfg.lambda_p)
    add("user_cluster_factors", x, a * q, cfg.lambda_pC)
    add("item_factors", i, b * z, cfg.lambda_q)
    add("item_cluster_factors", w, a * z, cfg.lambda_qC)
    for j in items:
        add("implicit_factors", j, weight * b * q, cfg.lambda_y)
    for g in set(groups):
        add("implicit_cluster_factors", g, np.count_nonzero(groups == g) * weight * a * q, cfg.lambda_yC)
    return loss, gradient


def reference_epoch(model, order, users, items, ratings, epoch_index=0, *, implicit_labels=None):
    rate = model.config.learning_rate
    for _ in range(epoch_index):
        rate *= model.config.rate_decay
    for r in order:
        _, gradient = loss_and_gradient(model, users[r], items[r], ratings[r], implicit_labels=implicit_labels)
        for (name, row), derivative in gradient.items():
            getattr(model, name)[row] -= rate * derivative
