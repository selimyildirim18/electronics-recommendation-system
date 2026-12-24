import os
import streamlit as st
import joblib
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

st.set_page_config(page_title="Electronics Recommender")
st.title("Electronics Product Recommender")
st.write("Get personalized product recommendations based on user history.")

REPO = "selimyildirim18/electronics-recommendation-system"

@st.cache_resource
def load_data():
    try:
        R_path = hf_hub_download(repo_id=REPO, filename="rating_matrix.pkl")
        S_path = hf_hub_download(repo_id=REPO, filename="similarity_matrix.pkl")
        stats_path = hf_hub_download(repo_id=REPO, filename="product_stats.pkl")
        top_path = hf_hub_download(repo_id=REPO, filename="top_review_based.pkl")

        R = joblib.load(R_path)
        S = joblib.load(S_path)
        stats = joblib.load(stats_path)
        top_rev = joblib.load(top_path)

        return R, S, stats, top_rev
    except Exception as e:
        st.error(f"Model yuklenemedi: {e}")
        return None, None, None, None

with st.spinner("Loading recommendation engine..."):
    R, S, stats, top_rev = load_data()

def rec_user(user_id, n=5, alpha=0.85):
    if user_id not in R.index:
        rec = top_rev[["product_id", "rating_count", "rating_mean", "review_score"]].head(n).copy()
        rec.insert(0, "user_id", user_id)
        rec["final_score"] = rec["review_score"]
        return rec, "cold_start"

    u_vec = R.loc[user_id]
    mask = u_vec > 0

    if mask.sum() == 0:
        rec = top_rev[["product_id", "rating_count", "rating_mean", "review_score"]].head(n).copy()
        rec.insert(0, "user_id", user_id)
        rec["final_score"] = rec["review_score"]
        return rec, "cold_start"

    rated_items = u_vec.index[mask]
    sim_part = S.loc[:, rated_items].values @ u_vec.loc[rated_items].values
    sim_scr = pd.Series(sim_part, index=R.columns)
    sim_scr = sim_scr[~mask]

    if sim_scr.max() > sim_scr.min():
        sim_norm = (sim_scr - sim_scr.min()) / (sim_scr.max() - sim_scr.min())
    else:
        sim_norm = sim_scr * 0.0

    qual = stats.set_index("product_id")["review_score"].reindex(sim_norm.index).fillna(0)
    if qual.max() > qual.min():
        qual_norm = (qual - qual.min()) / (qual.max() - qual.min())
    else:
        qual_norm = qual * 0.0

    f_score = alpha * sim_norm + (1 - alpha) * qual_norm
    top_items = f_score.sort_values(ascending=False).head(n).index

    out = (
        stats.set_index("product_id")
        .loc[top_items, ["rating_count", "rating_mean", "review_score"]]
        .reset_index()
    )
    out.insert(0, "user_id", user_id)
    out.insert(2, "final_score", f_score.loc[top_items].values)

    return out, "personalized"

if R is not None:
    tab1, tab2 = st.tabs(["User Recommendations", "Top Products"])

    with tab1:
        users = sorted(R.index.tolist())

        in_mode = st.radio("Input Mode", ["Select from list", "Enter User ID manually"], horizontal=True)

        if in_mode == "Select from list":
            user_id = st.selectbox("Select User ID", users)
        else:
            user_id = st.text_input("Enter User ID", placeholder="e.g. A1YS9MDZP93857")

        n = st.slider("Number of Recommendations", 3, 15, 5)
        alpha = st.slider("Personalization Weight (alpha)", 0.0, 1.0, 0.85, 0.05,
                          help="Higher = more personalized, Lower = more popular items")

        if st.button("Get Recommendations"):
            if not user_id:
                st.warning("Please enter a user ID.")
            else:
                rec, mode = rec_user(user_id, n=n, alpha=alpha)

                if mode == "cold_start":
                    st.info("User not found — showing top-rated products.")
                else:
                    st.success(f"Personalized recommendations for **{user_id}**")

                rec["rating_mean"] = rec["rating_mean"].round(2)
                rec["final_score"] = rec["final_score"].round(4)
                rec["review_score"] = rec["review_score"].round(4)

                st.dataframe(
                    rec[["product_id", "rating_count", "rating_mean", "final_score"]].reset_index(drop=True),
                    use_container_width=True
                )

                if mode == "personalized":
                    rated = R.loc[user_id]
                    rated_prod = rated[rated > 0].reset_index()
                    rated_prod.columns = ["product_id", "rating"]
                    st.subheader("User's Rated Products")
                    st.dataframe(rated_prod, use_container_width=True)

    with tab2:
        st.subheader("Top 50 Products by Review Score")
        top_df = top_rev[["product_id", "rating_count", "rating_mean", "review_score"]].copy()
        top_df["rating_mean"] = top_df["rating_mean"].round(2)
        top_df["review_score"] = top_df["review_score"].round(4)
        st.dataframe(top_df.reset_index(drop=True), use_container_width=True)

        st.subheader("Rating Distribution")
        rating_dist = stats["rating_mean"].round().value_counts().sort_index().reset_index()
        rating_dist.columns = ["Rating", "Count"]
        st.bar_chart(rating_dist.set_index("Rating"))
