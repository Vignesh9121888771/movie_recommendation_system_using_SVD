"""Streamlit movie recommender: sidebar controls, four tabs, new-user box."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from data import build_matrix, load_movielens, make_synthetic, train_test_split
from math_demo import gaussian_elimination, matrix_facts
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
    R_train = build_matrix(*train, n_users, n_items)
    model = SVDRecommender().fit(R_train)
    return real, titles, n_users, n_items, len(ratings), train, test, R_train, model


real, titles, n_users, n_items, n_ratings, train, test, R_train, model = load_everything()
if not real:
    st.warning("Showing SYNTHETIC demo data. Put the MovieLens 'ml-100k' folder "
               "next to app.py to use real ratings.")

# ---------------- sidebar: the three controls ----------------
max_k = min(n_users, n_items)
with st.sidebar:
    st.header("Controls")
    k = st.slider("Hidden factors (k)", 1, min(100, max_k), 10)
    user = st.number_input("User number", 1, n_users, 1) - 1
    min_ratings = st.slider("Min ratings per movie", 0, 100, 20)
    st.caption("Movies with fewer ratings than this are never recommended.")

te_u, te_i, te_r = test
pred = model.predict_matrix(k)[te_u, te_i]

tab_rec, tab_sim, tab_math, tab_eval = st.tabs(
    ["Recommend", "Similar movies", "Maths", "Evaluation"])

# ======================= Tab 1: recommendations =======================
with tab_rec:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("RMSE (hidden ratings)", f"{rmse(te_r, pred):.3f}")
    c2.metric("MAE", f"{mae(te_r, pred):.3f}")
    c3.metric("Movie-average RMSE", f"{rmse(te_r, model.item_mean[te_i]):.3f}")
    c4.metric("Matrix filled", f"{100 * n_ratings / (n_users * n_items):.1f}%")
    st.caption("RMSE is measured on 20% of ratings hidden during training. Lower is better.")

    st.subheader(f"Top 10 recommendations for user {user + 1}")
    recs = model.recommend(user, k, n=10, titles=titles, min_ratings=min_ratings)
    st.table({"Movie": [r[1] for r in recs],
              "Predicted rating": [round(r[2], 2) for r in recs]})

    st.subheader("Try it yourself: rate a few movies")
    st.write("Pick movies you know and rate them. A new user is placed in the same "
             "taste space as everyone else, then the usual prediction is applied.")
    popular = list(np.argsort(-model.counts)[:30])
    chosen = st.multiselect("Movies you have seen", popular,
                            default=popular[:5], format_func=lambda j: titles[j])
    mine = {}
    cols = st.columns(min(len(chosen), 5) or 1)
    for n, j in enumerate(chosen):
        mine[int(j)] = cols[n % len(cols)].slider(titles[j], 1, 5, 4, key=f"my_{j}")
    if st.button("Get my recommendations"):
        if len(mine) < 3:
            st.error("Rate at least 3 movies first.")
        else:
            mine_recs = model.fold_in(mine, k, n=10, titles=titles,
                                      min_ratings=min_ratings)
            st.success("Your top picks")
            st.table({"Movie": [r[1] for r in mine_recs],
                      "Predicted rating": [round(r[2], 2) for r in mine_recs]})

# ======================= Tab 2: similar movies + scatter =======================
with tab_sim:
    st.subheader("Similar movies (distance in taste space)")
    movie = st.selectbox("Pick a movie", range(n_items), format_func=lambda j: titles[j])
    sim = model.similar_items(movie, k, n=5)
    st.table({"Movie": [titles[j] for j, _ in sim],
              "Cosine similarity": [round(s, 2) for _, s in sim]})

    st.subheader("Movies in taste space")
    st.write("Each dot is a movie placed by the first two SVD directions "
             "(rows of V_2 Σ_2). Movies close together are rated alike. "
             "Direction 1 mostly reflects popularity.")
    pos = model.Vt[:2].T * model.S[:2]
    popular_enough = model.counts >= max(min_ratings, 1)
    group = np.full(n_items, "Other movies", dtype=object)
    group[[j for j, _ in sim]] = "Similar"
    group[movie] = "Selected"
    frame = pd.DataFrame({"direction 1": pos[:, 0], "direction 2": pos[:, 1],
                          "movie": titles, "group": group})[popular_enough]
    st.scatter_chart(frame, x="direction 1", y="direction 2", color="group",
                     height=420)

# ======================= Tab 3: maths =======================
with tab_math:
    facts = matrix_facts(np.nan_to_num(R_train))  # unrated cells counted as 0 here
    st.subheader("Matrix facts")
    st.write(f"Ratings matrix: {n_users} users x {n_items} movies. Each user is a vector "
             f"in R^{n_items}; each movie is a vector in R^{n_users}.")
    st.write(f"Rank = {facts['rank']}, nullity = {facts['nullity']}, "
             f"rank + nullity = {facts['columns']} (columns).")
    st.write(f"At k = {k}: U_k is {n_users} x {k}, S_k is {k} x {k}, V_k^T is {k} x {n_items}. "
             f"Storing them takes {k * (n_users + n_items + 1)} numbers instead of "
             f"{n_users * n_items}.")
    st.latex(r"\hat R_k = U_k \Sigma_k V_k^T + \text{user average}")

    st.subheader("Ratings matrix before and after SVD")
    st.write("Left: ratings we know (grey is empty). Right: every cell filled by the "
             f"rank-{k} model. Shown for the 40 users and 60 movies with the most ratings.")
    rows = np.argsort(-model.seen.sum(axis=1))[:40]
    cols_ = np.argsort(-model.counts)[:60]
    known = R_train[np.ix_(rows, cols_)]
    filled = model.predict_matrix(k)[np.ix_(rows, cols_)]
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#e6e6e6")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, data, name in ((axes[0], np.ma.masked_invalid(known), "Known ratings"),
                           (axes[1], filled, f"Predicted at k = {k}")):
        im = ax.imshow(data, cmap=cmap, vmin=1, vmax=5, aspect="auto")
        ax.set_title(name)
        ax.set_xlabel("movies")
        ax.set_ylabel("users")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im, ax=axes, label="rating", shrink=0.8)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Singular values")
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.semilogy(np.arange(1, 51), model.S[:50])
    ax.axvline(k, linestyle="--", color="red", label=f"k = {k}")
    ax.set_xlabel("index i")
    ax.set_ylabel("singular value (log scale)")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)
    st.write("The first singular value is far larger than the rest: it mostly captures "
             "overall movie popularity (some movies are simply rated higher). The later "
             "ones carry the differences in taste between users.")

    st.subheader("Eigenvalue relationship")
    st.write("Singular values are the square roots of the eigenvalues of A^T A.")
    st.caption("Computed on the ratings matrix with unrated cells set to 0, so these "
               "values differ from the graph above.")
    st.table({"singular value": facts["top_sigma"].round(2).tolist(),
              "sqrt(eigenvalue)": facts["sqrt_eigenvalues"].round(2).tolist()})

    with st.expander("Separate demo: Gaussian elimination (Module 5)"):
        A = np.array([[2, 1, -1], [-3, -1, 2], [-2, 1, 2]])
        b = np.array([8, -11, -3])
        st.write("Augmented matrix [A | b]:")
        st.write(np.column_stack([A, b]))
        st.write("Solution (x, y, z):", gaussian_elimination(A, b))

# ======================= Tab 4: evaluation =======================
with tab_eval:
    st.subheader("Choosing k: error on hidden ratings")
    ks = [1, 2, 3, 5, 10, 20, 30, 50]
    errs = [rmse(te_r, model.predict_matrix(j)[te_u, te_i]) for j in ks]
    base = rmse(te_r, model.item_mean[te_i])
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(ks, errs, marker="o", label="SVD")
    ax.axhline(base, linestyle="--", color="grey", label="movie average")
    ax.set_xlabel("k")
    ax.set_ylabel("RMSE")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)
    st.write("Too small a k misses real tastes. Too large a k memorises noise. "
             "The best k is usually somewhere in between.")
    st.table({"k": ks, "RMSE": [round(e, 3) for e in errs],
              "Better than movie average by": [f"{100 * (base - e) / base:.1f}%"
                                                for e in errs]})
