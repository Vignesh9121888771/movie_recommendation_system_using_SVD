"""Loading ratings: real MovieLens 100K if present, else synthetic data."""
from pathlib import Path

import numpy as np


def load_movielens(folder):
    """Read u.data and u.item from an extracted ml-100k folder."""
    folder = Path(folder)
    raw = np.loadtxt(folder / "u.data", dtype=int)  # user, item, rating, time
    titles = []
    with open(folder / "u.item", encoding="latin-1") as f:
        for line in f:
            titles.append(line.split("|")[1])
    return raw[:, 0] - 1, raw[:, 1] - 1, raw[:, 2].astype(float), titles


def make_synthetic(n_users=300, n_items=200, rank=3, density=0.15, seed=0):
    """Fake ratings built from a few hidden 'taste' factors (for testing only)."""
    rng = np.random.default_rng(seed)
    U = rng.normal(size=(n_users, rank))
    V = rng.normal(size=(n_items, rank))
    true = 3.4 + 1.3 * (U @ V.T) / np.sqrt(rank) + rng.normal(0, 0.25, (n_users, n_items))
    true = np.clip(np.rint(true), 1, 5)
    keep = rng.random((n_users, n_items)) < density
    users, items = np.where(keep)
    titles = [f"Synthetic movie {i + 1}" for i in range(n_items)]
    return users, items, true[users, items], titles


def build_matrix(users, items, ratings, n_users, n_items):
    """Ratings matrix with nan where the user has not rated the movie."""
    R = np.full((n_users, n_items), np.nan)
    R[users, items] = ratings
    return R


def train_test_split(users, items, ratings, test_fraction=0.2, seed=0):
    """Hide a random part of the known ratings to test predictions on."""
    order = np.random.default_rng(seed).permutation(len(ratings))
    cut = int(len(ratings) * (1 - test_fraction))
    tr, te = order[:cut], order[cut:]
    return (users[tr], items[tr], ratings[tr]), (users[te], items[te], ratings[te])
