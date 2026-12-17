# Movie Recommendation Using SVD

## 1. Title page
Project title, course (Linear Algebra Essentials), team members, guide, date.

## 2. Abstract
We predict the ratings users would give to movies they have not seen. The
ratings form a mostly empty matrix. Singular Value Decomposition finds a few
hidden "taste factors" in it, and a rank-k approximation fills the gaps.

## 3. Introduction
Streaming and shopping sites must pick items from thousands of options. The
user-by-movie ratings table is a matrix, so linear algebra applies directly.

## 4. Problem statement
Only a small part of the ratings matrix is known (about 6% in MovieLens 100K).
How well can we predict the rest?

## 5. Objectives
Build an SVD recommender; choose k; measure RMSE against simple baselines;
recommend movies and find similar movies.

## 6. Linear algebra concepts
| Concept | Where it appears | Module |
|---|---|---|
| Vectors, scalars | Each user and each movie is a vector of ratings | 1 |
| Basis and dimension | Taste factors as a basis; k is the dimension used | 2 |
| Matrix operations | U_k S_k V_k^T, matrix-vector products for scores | 3 |
| Rank and nullity | Rank of the ratings matrix | 4 |
| Gaussian elimination | Separate demo in the app | 5 |
| Eigenvalues | sigma_i^2 are eigenvalues of A^T A | 6 |
| SVD, dimensionality reduction | The whole project | 10 |

## 7. Mathematical formulas
- Fill gaps with the movie average, subtract each user's average -> matrix A
- A = U S V^T and A_k = U_k S_k V_k^T
- Predicted rating = (A_k)_ij + user average, limited to 1..5
- RMSE = sqrt( mean (actual - predicted)^2 ), MAE = mean |actual - predicted|
- Cosine similarity of two movies in taste space

## 8. System architecture
Ratings file -> matrix -> fill and centre -> SVD -> keep k -> predict -> rank unseen movies

## 9. Implementation details
data.py, recommender.py, metrics.py, math_demo.py, app.py.
20% of known ratings are hidden for testing.

## 10. Screenshots
(Add your own from the running app.)

## 11. Experimental results
(Copy outputs/results.csv from a run on REAL MovieLens data. Report the
mean of the three splits. Do not use synthetic results.)

## 12. Conclusion
(Write after seeing your results: does SVD beat the baselines? Which k is best?)

## 13. Limitations and future enhancements
- Filling gaps with averages is simple but crude; iterative methods
  (for example, repeatedly re-filling gaps from the rank-k estimate) can do better.
- New users or movies with no ratings cannot be handled (the cold-start problem).
- SVD ignores side information such as genre.

## 14. References
(List only sources your team actually read, such as your textbook, the
MovieLens dataset page from GroupLens, and the numpy.linalg.svd documentation.)
