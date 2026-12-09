"""
Machine Learning and Recommendation Systems - live demo
=======================================================

A small, dependency-light demo (NumPy only) that compares four rating
predictors on a synthetic user-item rating matrix:

  1. Global mean baseline
  2. Bias baseline (global mean + user bias + item bias)
  3. Item-based collaborative filtering (cosine similarity, k nearest items)
  4. Matrix factorization trained with stochastic gradient descent (SGD)

It then prints the top-5 recommendations for one user.

Run:
    pip install numpy
    python doc/demo_recommender.py

The data is synthetic so the demo is fully reproducible (fixed seed) and needs
no download. To try a real dataset, replace `make_data()` with a loader for
MovieLens 100K (https://grouplens.org/datasets/movielens/100k/).
"""

import numpy as np

SEED = 42
N_USERS, N_ITEMS, N_GENRES = 200, 60, 4
DENSITY = 0.20          # share of the matrix that is observed
GENRES = ["Sci-Fi", "Comedy", "Drama", "Horror"]


def make_data(rng):
    """Generate ratings from hidden user tastes and item genres."""
    item_genre = rng.integers(0, N_GENRES, N_ITEMS)
    item_vec = np.eye(N_GENRES)[item_genre] + rng.normal(0, 0.15, (N_ITEMS, N_GENRES))
    user_vec = rng.dirichlet(np.ones(N_GENRES) * 0.6, N_USERS)
    user_bias = rng.normal(0, 0.4, N_USERS)
    item_bias = rng.normal(0, 0.4, N_ITEMS)
    true = 2.2 + 2.6 * user_vec @ item_vec.T + user_bias[:, None] + item_bias[None, :]
    true = np.clip(true + rng.normal(0, 0.35, true.shape), 1, 5)
    mask = rng.random(true.shape) < DENSITY
    titles = [f"{GENRES[g]} film #{i + 1:02d}" for i, g in enumerate(item_genre)]
    return np.round(true * 2) / 2, mask, titles, user_vec


def split(mask, rng, test_share=0.2):
    obs = np.argwhere(mask)
    rng.shuffle(obs)
    n_test = int(len(obs) * test_share)
    return obs[n_test:], obs[:n_test]


def rmse(pred_fn, R, pairs):
    err = [(R[u, i] - pred_fn(u, i)) ** 2 for u, i in pairs]
    return float(np.sqrt(np.mean(err)))


def precision_at_k(score_matrix, R, test, train_mask, k=5, like=4.0):
    """Share of the top-k unseen items that the user rated >= `like` in the test set."""
    test_likes = {}
    for u, i in test:
        if R[u, i] >= like:
            test_likes.setdefault(u, set()).add(i)
    hits, total = 0, 0
    for u, liked in test_likes.items():
        scores = score_matrix[u].copy()
        scores[train_mask[u]] = -np.inf          # never recommend what was trained on
        top = np.argsort(-scores)[:k]
        hits += len(set(top) & liked)
        total += k
    return hits / total


def main():
    rng = np.random.default_rng(SEED)
    R, mask, titles, _ = make_data(rng)
    train, test = split(mask, rng)
    train_mask = np.zeros_like(mask)
    train_mask[train[:, 0], train[:, 1]] = True
    Rtr = np.where(train_mask, R, 0.0)

    sparsity = 1 - mask.mean()
    print(f"Users: {N_USERS}  Items: {N_ITEMS}  Ratings: {mask.sum()}  "
          f"Sparsity: {sparsity:.0%}")
    print(f"Train ratings: {len(train)}  Test ratings: {len(test)}\n")

    # 1. Global mean
    mu = Rtr[train_mask].mean()
    r_global = rmse(lambda u, i: mu, R, test)

    # 2. Bias baseline (regularised)
    lam = 5.0
    bu = np.zeros(N_USERS)
    bi = np.zeros(N_ITEMS)
    for _ in range(10):
        bi = np.array([(Rtr[train_mask[:, i], i] - mu - bu[train_mask[:, i]]).sum()
                       / (lam + train_mask[:, i].sum()) for i in range(N_ITEMS)])
        bu = np.array([(Rtr[u, train_mask[u]] - mu - bi[train_mask[u]]).sum()
                       / (lam + train_mask[u].sum()) for u in range(N_USERS)])
    baseline = lambda u, i: mu + bu[u] + bi[i]
    r_bias = rmse(baseline, R, test)

    # 3. Item-based CF on residuals (adjusted cosine)
    resid = np.where(train_mask, Rtr - (mu + bu[:, None] + bi[None, :]), 0.0)
    norms = np.linalg.norm(resid, axis=0) + 1e-9
    sim = (resid.T @ resid) / np.outer(norms, norms)
    np.fill_diagonal(sim, 0)
    K = 15

    def item_cf(u, i):
        rated = np.where(train_mask[u])[0]
        if len(rated) == 0:
            return baseline(u, i)
        s = sim[i, rated]
        top = np.argsort(-s)[:K]
        s, rated = s[top], rated[top]
        if np.abs(s).sum() < 1e-9:
            return baseline(u, i)
        return baseline(u, i) + (s @ resid[u, rated]) / np.abs(s).sum()

    r_cf = rmse(item_cf, R, test)

    # 4. Matrix factorization with SGD
    F, lr, reg, epochs = 4, 0.02, 0.1, 100
    P = rng.normal(0, 0.1, (N_USERS, F))
    Q = rng.normal(0, 0.1, (N_ITEMS, F))
    mbu, mbi = np.zeros(N_USERS), np.zeros(N_ITEMS)
    order = train.copy()
    for _ in range(epochs):
        rng.shuffle(order)
        for u, i in order:
            e = R[u, i] - (mu + mbu[u] + mbi[i] + P[u] @ Q[i])
            mbu[u] += lr * (e - reg * mbu[u])
            mbi[i] += lr * (e - reg * mbi[i])
            P[u], Q[i] = P[u] + lr * (e * Q[i] - reg * P[u]), Q[i] + lr * (e * P[u] - reg * Q[i])
    mf_scores = mu + mbu[:, None] + mbi[None, :] + P @ Q.T
    r_mf = rmse(lambda u, i: mf_scores[u, i], R, test)

    # Precision@5 for ranking quality
    pop_scores = np.tile(Rtr.sum(0) / (train_mask.sum(0) + 1e-9), (N_USERS, 1))
    p_pop = precision_at_k(pop_scores, R, test, train_mask)
    p_mf = precision_at_k(mf_scores, R, test, train_mask)

    print("Test RMSE (lower is better)")
    print(f"  Global mean baseline     {r_global:.3f}")
    print(f"  User + item bias         {r_bias:.3f}")
    print(f"  Item-based CF (k={K})     {r_cf:.3f}")
    print(f"  Matrix factorization     {r_mf:.3f}")
    print("\nPrecision@5 on liked test items (higher is better)")
    print(f"  Most-popular items       {p_pop:.3f}")
    print(f"  Matrix factorization     {p_mf:.3f}")

    user = 7
    seen = train_mask[user]
    scores = mf_scores[user].copy()
    scores[seen] = -np.inf
    top5 = np.argsort(-scores)[:5]
    liked = [titles[i] for i in np.where(seen)[0] if R[user, i] >= 4]
    print(f"\nUser {user} rated highly: {', '.join(liked) or '(none)'}")
    print("Top-5 recommendations:")
    for rank, i in enumerate(top5, 1):
        print(f"  {rank}. {titles[i]:<20} predicted {mf_scores[user, i]:.2f}")


if __name__ == "__main__":
    main()
