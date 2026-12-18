"""SVD recommender: fill gaps, centre, factorise, keep k factors."""
import numpy as np


class SVDRecommender:
    def fit(self, R):
        """R: users x movies matrix with nan for missing ratings."""
        self.seen = ~np.isnan(R)
        counts = self.seen.sum(axis=0)
        self.counts = counts  # number of training ratings per movie
        self.global_mean = float(np.nanmean(R))
        sums = np.nansum(R, axis=0)
        self.item_mean = np.where(counts > 0, sums / np.maximum(counts, 1), self.global_mean)
        filled = np.where(self.seen, R, self.item_mean)
        self.user_mean = filled.mean(axis=1, keepdims=True)
        # SVD is computed once; any k can then be tried cheaply
        self.U, self.S, self.Vt = np.linalg.svd(filled - self.user_mean, full_matrices=False)
        return self

    def _k(self, k):
        return max(1, min(int(k), len(self.S)))

    def predict_matrix(self, k):
        k = self._k(k)
        approx = (self.U[:, :k] * self.S[:k]) @ self.Vt[:k] + self.user_mean
        return np.clip(approx, 1, 5)

    def recommend(self, user, k, n=10, titles=None, min_ratings=0):
        """Top n unseen movies for one user: list of (index, title, rating)."""
        k = self._k(k)
        scores = (self.U[user, :k] * self.S[:k]) @ self.Vt[:k] + self.user_mean[user, 0]
        scores = np.clip(scores, 1, 5)
        scores[self.seen[user]] = -np.inf  # never re-recommend a rated movie
        scores[self.counts < min_ratings] = -np.inf  # skip rarely-rated movies
        best = np.argsort(scores)[::-1][:n]
        best = [j for j in best if np.isfinite(scores[j])]
        return [(int(j), titles[j] if titles else str(j), float(scores[j])) for j in best]

    def similar_items(self, item, k, n=5):
        """Movies closest to `item` in the k-dimensional taste space."""
        k = self._k(k)
        vectors = self.Vt[:k].T * self.S[:k]
        norms = np.linalg.norm(vectors, axis=1) + 1e-12
        sims = (vectors @ vectors[item]) / (norms * norms[item])
        sims[item] = -np.inf
        best = np.argsort(sims)[::-1][:n]
        return [(int(j), float(sims[j])) for j in best]

    def fold_in(self, my_ratings, k, n=10, min_ratings=0, titles=None):
        """Recommend for a NEW user who is not in the matrix.

        my_ratings: {movie index: rating}. Same recipe as fit(): fill gaps with
        the movie average, subtract this user's average, then project the row onto
        the k taste directions (a V_k) and map back (a V_k V_k^T) before adding the
        average again.
        """
        k = self._k(k)
        row = self.item_mean.copy()
        for j, r in my_ratings.items():
            row[j] = r
        mu = row.mean()
        a = row - mu
        coords = a @ self.Vt[:k].T          # position of the user in taste space
        scores = np.clip(coords @ self.Vt[:k] + mu, 1, 5)
        for j in my_ratings:
            scores[j] = -np.inf             # never re-recommend a rated movie
        scores[self.counts < min_ratings] = -np.inf
        best = [j for j in np.argsort(scores)[::-1][:n] if np.isfinite(scores[j])]
        return [(int(j), titles[j] if titles else str(j), float(scores[j])) for j in best]
