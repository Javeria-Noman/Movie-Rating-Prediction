import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity

# Apne data folder ka path yahan likhein
PATH = r"D:\My Downloads\archive\ml-latest-small"

st.set_page_config(page_title="Movie Rating Prediction", page_icon="🎬", layout="wide")


@st.cache_data
def load_data():
    ratings = pd.read_csv(PATH + r"\ratings.csv")
    movies = pd.read_csv(PATH + r"\movies.csv")
    data = ratings.merge(movies, on="movieId", how="left")
    return ratings, movies, data


@st.cache_resource
def build_model():
    ratings, _, _ = load_data()
    mat = ratings.pivot_table(index="userId", columns="movieId", values="rating")
    user_mean = mat.mean(axis=1)
    centered = mat.sub(user_mean, axis=0)
    sim = pd.DataFrame(
        cosine_similarity(centered.fillna(0)), index=mat.index, columns=mat.index
    )
    return mat, user_mean, centered, sim


ratings, movies, data = load_data()
mat, user_mean, centered, sim = build_model()


def predict(user, movie, k=30, clip=True):
    if movie not in mat.columns:
        return float(user_mean[user])
    others = centered[movie].dropna()
    s = sim.loc[user, others.index].drop(user, errors="ignore")
    s = s[s > 0].nlargest(k)
    if s.empty:
        return float(user_mean[user])
    score = user_mean[user] + (s * others[s.index]).sum() / s.sum()
    return float(np.clip(score, 0.5, 5)) if clip else float(score)


st.title("🎬 Movie Rating Prediction")
st.caption("MovieLens Latest Small | User-based Collaborative Filtering")

tab_over, tab_eda, tab_models, tab_rec, tab_pred = st.tabs(
    ["Overview", "EDA", "Model Comparison", "Recommendations", "Predict a movie"]
)

# ---------------- Overview ----------------
with tab_over:
    st.subheader("Business problem")
    st.write(
        "Platforms par hazaron movies hoti hain, lekin har user ne kuch hi dekhi hoti hain. "
        "Humara model andaza lagata hai ke user ek na dekhi hui movie ko kitni rating dega, "
        "taake behtar recommendations di ja saken."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ratings", f"{len(ratings):,}")
    c2.metric("Users", ratings["userId"].nunique())
    c3.metric("Movies", ratings["movieId"].nunique())
    sparsity = 1 - len(ratings) / (ratings["userId"].nunique() * ratings["movieId"].nunique())
    c4.metric("Sparsity", f"{sparsity:.1%}")
    st.write(
        "**Workflow:** data cleaning, EDA, baseline, linear regression, "
        "collaborative filtering, evaluation (MAE, MSE, RMSE), prediction."
    )

# ---------------- EDA ----------------
with tab_eda:
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Rating distribution**")
        fig, ax = plt.subplots()
        sns.countplot(data=data, x="rating", ax=ax)
        ax.set_xlabel("Rating")
        ax.set_ylabel("Count")
        st.pyplot(fig)

        st.markdown("**Ratings per user**")
        fig, ax = plt.subplots()
        sns.histplot(data["userId"].value_counts(), bins=50, ax=ax)
        ax.set_xlabel("Number of ratings")
        ax.set_ylabel("Number of users")
        st.pyplot(fig)

    with col2:
        st.markdown("**Top 10 most rated movies**")
        top_movies = data["title"].value_counts().head(10)
        fig, ax = plt.subplots()
        sns.barplot(x=top_movies.values, y=top_movies.index, ax=ax)
        ax.set_xlabel("Number of ratings")
        st.pyplot(fig)

        st.markdown("**Average rating of movies (50+ ratings)**")
        stats = data.groupby("title")["rating"].agg(["count", "mean"])
        popular = stats[stats["count"] >= 50]
        fig, ax = plt.subplots()
        sns.histplot(popular["mean"], bins=20, ax=ax)
        ax.set_xlabel("Average rating")
        st.pyplot(fig)

    st.markdown("**Best rated movies (50+ ratings)**")
    st.dataframe(
        popular.sort_values("mean", ascending=False).head(10).round(2),
        use_container_width=True,
    )

# ---------------- Model comparison ----------------
with tab_models:
    st.caption("Yeh nateeje aap ki notebook ke test set (20%) par nikle hain.")
    results = pd.DataFrame(
        {
            "Model": ["Baseline", "Linear Regression", "Collaborative Filtering"],
            "MAE": [0.832, 0.686, 0.670],
            "MSE": [1.100, 0.797, 0.786],
            "RMSE": [1.049, 0.893, 0.887],
        }
    )
    st.dataframe(results, hide_index=True, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**RMSE comparison (kam behtar hai)**")
        fig, ax = plt.subplots()
        sns.barplot(data=results, x="Model", y="RMSE", ax=ax)
        ax.set_ylim(0.8, 1.1)
        plt.xticks(rotation=15)
        st.pyplot(fig)
    with col2:
        st.markdown("**Best k (validation RMSE)**")
        ktab = pd.DataFrame({"k": [10, 30, 50, 100], "RMSE": [0.8905, 0.8854, 0.8860, 0.8864]})
        fig, ax = plt.subplots()
        sns.lineplot(data=ktab, x="k", y="RMSE", marker="o", ax=ax)
        st.pyplot(fig)

    st.success("Best model: Collaborative Filtering (k = 30), RMSE 0.887")
    st.write(
        "**Limitations:** cold start, sparsity, random split, aur genres/tags abhi use nahi hue."
    )

# ---------------- Recommendations ----------------
with tab_rec:
    user = st.selectbox("User ID", list(mat.index), key="rec_user")
    k = st.slider("Similar users (k)", 10, 100, 30, 10, key="rec_k")
    st.write(f"Is user ki average rating: **{user_mean[user]:.2f}**")
    n = st.slider("Kitni movies dikhani hain?", 5, 20, 10)
    if st.button("Recommend karo"):
        with st.spinner("Predictions ban rahi hain..."):
            seen = set(ratings[ratings["userId"] == user]["movieId"])
            counts = ratings["movieId"].value_counts()
            cands = [m for m in counts[counts >= 20].index if m not in seen]
            # ranking ke liye unclipped score, taake sab 5.0 na ho jayen
            scores = [predict(user, m, k, clip=False) for m in cands]
        recs = pd.DataFrame({"movieId": cands, "score": scores}).merge(movies, on="movieId")
        recs["Predicted rating"] = recs["score"].clip(0.5, 5).round(2)
        top = recs.sort_values("score", ascending=False).head(n)
        st.dataframe(
            top[["title", "genres", "Predicted rating"]],
            hide_index=True,
            use_container_width=True,
        )

# ---------------- Predict one movie ----------------
with tab_pred:
    user2 = st.selectbox("User ID", list(mat.index), key="pred_user")
    k2 = st.slider("Similar users (k)", 10, 100, 30, 10, key="pred_k")
    title = st.selectbox("Movie chunein", movies["title"].sort_values())
    movie_id = movies.loc[movies["title"] == title, "movieId"].iloc[0]
    if st.button("Rating predict karo"):
        pred = predict(user2, movie_id, k2)
        st.metric("Predicted rating", f"{pred:.2f} / 5")
        actual = ratings[
            (ratings["userId"] == user2) & (ratings["movieId"] == movie_id)
        ]["rating"]
        if len(actual):
            st.info(f"User ne asal mein yeh rating di thi: {actual.iloc[0]}")
        else:
            st.success("User ne yeh movie abhi tak rate nahi ki.")
