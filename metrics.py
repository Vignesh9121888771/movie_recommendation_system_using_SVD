"""Prediction quality measures (lower is better for both)."""
import numpy as np


def rmse(actual, predicted):
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))


def mae(actual, predicted):
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(predicted))))


def storage_values(m, n, k):
    """Numbers stored by the rank-k factors vs the full m x n matrix."""
    return k * (m + n + 1), m * n
