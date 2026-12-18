"""Run with:  python -m pytest"""
import numpy as np
import pytest

from data import build_matrix, make_synthetic, train_test_split
from math_demo import gaussian_elimination, matrix_facts
from metrics import rmse
from recommender import SVDRecommender

users, items, ratings, titles = make_synthetic()
N_U, N_I = users.max() + 1, len(titles)
train, test = train_test_split(users, items, ratings)
R = build_matrix(*train, N_U, N_I)
model = SVDRecommender().fit(R)


def test_split_has_no_overlap():
    a = set(zip(train[0], train[1]))
    b = set(zip(test[0], test[1]))
    assert not a & b
    assert len(train[2]) + len(test[2]) == len(ratings)


def test_predictions_stay_between_1_and_5():
    P = model.predict_matrix(5)
    assert P.min() >= 1 and P.max() <= 5


def test_svd_beats_the_movie_average_baseline():
    te_u, te_i, te_r = test
    baseline = rmse(te_r, model.item_mean[te_i])
    assert rmse(te_r, model.predict_matrix(3)[te_u, te_i]) < baseline


def test_recommendations_exclude_rated_movies():
    recs = model.recommend(0, 3, n=10, titles=titles)
    assert len(recs) == 10
    rated = set(np.where(model.seen[0])[0])
    assert not rated & {r[0] for r in recs}


def test_recommendations_are_sorted():
    scores = [r[2] for r in model.recommend(5, 3, n=10)]
    assert scores == sorted(scores, reverse=True)


def test_similar_items_exclude_itself():
    assert 7 not in [j for j, _ in model.similar_items(7, 3)]


def test_k_is_clamped():
    assert model.predict_matrix(10_000).shape == R.shape
    assert model.predict_matrix(0).shape == R.shape


def test_rank_nullity_and_eigenvalue_link():
    facts = matrix_facts(np.nan_to_num(R))
    assert facts["rank"] + facts["nullity"] == facts["columns"]
    assert np.allclose(facts["top_sigma"], facts["sqrt_eigenvalues"])


def test_gaussian_elimination():
    A = np.array([[2, 1, -1], [-3, -1, 2], [-2, 1, 2]])
    b = np.array([8, -11, -3])
    assert np.allclose(gaussian_elimination(A, b), [2, 3, -1])


def test_min_ratings_filter():
    recs = model.recommend(0, 3, n=10, min_ratings=30)
    assert recs and all(model.counts[j] >= 30 for j, _, _ in recs)


def test_fold_in_new_user():
    mine = {int(j): float(R[0, j]) for j in np.where(model.seen[0])[0]}
    recs = model.fold_in(mine, 3, n=10, titles=titles)
    assert len(recs) == 10
    assert not set(mine) & {r[0] for r in recs}
    assert all(1 <= r[2] <= 5 for r in recs)
    # a user folded in with an existing user's ratings gets similar scores to that user
    ref = model.predict_matrix(3)[0]
    got = np.array([ref[r[0]] for r in recs])
    assert np.mean(got) > np.mean(ref[~model.seen[0]])

