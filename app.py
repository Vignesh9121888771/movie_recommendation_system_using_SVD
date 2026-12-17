"""Day 3: Streamlit movie recommender."""
from pathlib import Path

import numpy as np
import streamlit as st

from data import build_matrix, load_movielens, make_synthetic, train_test_split
from metrics import mae, rmse
from recommender import SVDRecommender

st.set_page_config(page_title="SVD Movie Recommender", layout="wide")
st.title("SVD Movie Recommender")


@st.cache_resource
def load_everything():
    folder = Path(__file__).parent / "ml-100k"
    real = (folder / "u.data").exists()
    users, items, ratings, titles = (load_movielens(folder) if real else make_synthetic())
    n_users, n_items = int(users.max()) + 1, len(titles)
    train, test = train_test_split(users, items, ratings)
    model = SVDRecommender().fit(build_matrix(*train, n_users, n_items))
    return real, titles, n_users, n_items, len(ratings), train, test, model


real, titles, n_users, n_items, n_ratings, train, test, model = load_everything()
if not real:
    st.warning("Showing SYNTHETIC demo data. Put the MovieLens 'ml-100k' folder "
               "next to app.py to use real ratings.")

max_k = min(n_users, n_items)
k = st.slider("Number of hidden factors (k)", 1, min(100, max_k), 10)
user = st.number_input("User number", 1, n_users, 1) - 1

min_ratings = st.slider("Only recommend movies with at least this many ratings", 0, 100, 20)
st.subheader(f"Top 10 recommendations for user {user + 1}")
recs = model.recommend(user, k, n=10, titles=titles, min_ratings=min_ratings)
st.table({"Movie": [r[1] for r in recs],
          "Predicted rating": [round(r[2], 2) for r in recs]})

te_u, te_i, te_r = test
pred = model.predict_matrix(k)[te_u, te_i]
c1, c2, c3, c4 = st.columns(4)
c1.metric("RMSE (hidden ratings)", f"{rmse(te_r, pred):.3f}")
c2.metric("MAE", f"{mae(te_r, pred):.3f}")
c3.metric("Baseline RMSE (movie average)", f"{rmse(te_r, model.item_mean[te_i]):.3f}")
c4.metric("Matrix filled", f"{100 * n_ratings / (n_users * n_items):.1f}%")
st.caption("RMSE is measured on 20% of ratings hidden during training. Lower is better.")

# ---------------- Day 4: linear algebra behind the result ----------------
import matplotlib.pyplot as plt

from math_demo import gaussian_elimination, matrix_facts

st.header("Linear algebra behind the recommendations")

st.subheader("Similar movies (distance in taste space)")
movie = st.selectbox("Pick a movie", range(n_items), format_func=lambda j: titles[j])
sim = model.similar_items(movie, k, n=5)
st.table({"Movie": [titles[j] for j, _ in sim],
          "Cosine similarity": [round(s, 2) for _, s in sim]})

R_train = build_matrix(*train, n_users, n_items)
facts = matrix_facts(np.nan_to_num(R_train))  # unrated cells counted as 0 here
st.write(f"Ratings matrix: {n_users} users x {n_items} movies. Each user is a vector "
         f"in R^{n_items}; each movie is a vector in R^{n_users}.")
st.write(f"Rank = {facts['rank']}, nullity = {facts['nullity']}, "
         f"rank + nullity = {facts['columns']} (columns).")
st.write(f"At k = {k}: U_k is {n_users} x {k}, S_k is {k} x {k}, V_k^T is {k} x {n_items}. "
         f"Storing them takes {k * (n_users + n_items + 1)} numbers instead of "
         f"{n_users * n_items}.")
st.latex(r"\hat R_k = U_k \Sigma_k V_k^T + \text{user average}")

fig, ax = plt.subplots(figsize=(8, 3))
ax.semilogy(np.arange(1, 51), model.S[:50])
ax.axvline(k, linestyle="--", color="red", label=f"k = {k}")
ax.set_xlabel("index i")
ax.set_ylabel("singular value (log scale)")
ax.legend()
st.pyplot(fig)
plt.close(fig)
st.write("The first singular value is far larger than the rest: it mostly captures overall "
         "movie popularity (some movies are simply rated higher). The later ones carry the "
         "differences in taste between users.")

st.subheader("Choosing k: error on hidden ratings")
ks = [1, 2, 3, 5, 10, 20, 30, 50]
errs = [rmse(te_r, model.predict_matrix(j)[te_u, te_i]) for j in ks]
fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(ks, errs, marker="o")
ax.set_xlabel("k")
ax.set_ylabel("RMSE")
st.pyplot(fig)
plt.close(fig)
st.write("Too small a k misses real tastes. Too large a k memorises noise. "
         "The best k is usually somewhere in between.")

st.subheader("Eigenvalue relationship")
st.write("Singular values are the square roots of the eigenvalues of A^T A.")
st.caption("Computed on the ratings matrix with unrated cells set to 0, so these values "
           "differ from the graph above.")
st.table({"singular value": facts["top_sigma"].round(2).tolist(),
          "sqrt(eigenvalue)": facts["sqrt_eigenvalues"].round(2).tolist()})

with st.expander("Separate demo: Gaussian elimination (Module 5)"):
    A = np.array([[2, 1, -1], [-3, -1, 2], [-2, 1, 2]])
    b = np.array([8, -11, -3])
    st.write("Augmented matrix [A | b]:")
    st.write(np.column_stack([A, b]))
    st.write("Solution (x, y, z):", gaussian_elimination(A, b))
