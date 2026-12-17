"""Measure RMSE for several k values and save outputs/results.csv."""
import csv
from pathlib import Path

import numpy as np

from data import build_matrix, load_movielens, make_synthetic, train_test_split
from metrics import mae, rmse
from recommender import SVDRecommender

HERE = Path(__file__).parent
(HERE / "outputs").mkdir(exist_ok=True)
folder = HERE / "ml-100k"
real = (folder / "u.data").exists()
users, items, ratings, titles = load_movielens(folder) if real else make_synthetic()
print("Data:", "MovieLens 100K" if real else "SYNTHETIC (not valid for your report!)")

n_users, n_items = int(users.max()) + 1, len(titles)
rows = []
for seed in (0, 1, 2):  # three different random splits
    (tu, ti, tr), (eu, ei, er) = train_test_split(users, items, ratings, seed=seed)
    model = SVDRecommender().fit(build_matrix(tu, ti, tr, n_users, n_items))
    rows.append([seed, "global mean", "-", round(rmse(er, np.full(len(er), model.global_mean)), 3), ""])
    rows.append([seed, "movie mean", "-", round(rmse(er, model.item_mean[ei]), 3), ""])
    for k in (2, 5, 10, 20, 50):
        pred = model.predict_matrix(k)[eu, ei]
        rows.append([seed, "SVD", k, round(rmse(er, pred), 3), round(mae(er, pred), 3)])

header = ["split_seed", "method", "k", "rmse", "mae"]
with open(HERE / "outputs" / "results.csv", "w", newline="") as f:
    csv.writer(f).writerows([header] + rows)
for r in [header] + rows:
    print(*r, sep="  ")
