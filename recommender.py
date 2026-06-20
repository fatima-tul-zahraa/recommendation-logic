"""
Project 3: AI Recommendation Logic - Tech Stack Recommender
DecodeLabs Industrial Training Kit | Batch 2026

Goal: Map a user's raw skills to relevant career paths using
Content-Based Filtering (TF-IDF + Cosine Similarity).

Pipeline (the 4-step ranking pipeline from the training material):
  1. INGESTION -> Capture user state (minimum 3 skills)
  2. SCORING   -> TF-IDF vectorization + Cosine Similarity
  3. SORTING   -> Rank job roles by similarity score (descending)
  4. FILTERING -> Return Top-N most relevant career paths

Author: Fatima Tul Zahra (Fizz)
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------
# STEP 0: LOAD THE ITEM DATASET
# Job roles are the "items" in our recommendation engine,
# exactly as described in the Project 3 Capstone brief.
# ---------------------------------------------------------
def load_job_roles(csv_path="raw_skills.csv"):
    df = pd.read_csv(csv_path)
    print("=" * 55)
    print("DATASET LOADED")
    print("=" * 55)
    print(f"Total job roles available: {len(df)}")
    print(df["job_role"].to_string(index=False))
    return df


# ---------------------------------------------------------
# STEP 1: INGESTION
# Capture the user's raw skills. The spec requires a
# MINIMUM of 3 inputs to ensure sufficient data density
# for accurate matching.
# ---------------------------------------------------------
def ingest_user_skills(user_skills: list[str]) -> str:
    if len(user_skills) < 3:
        raise ValueError(
            f"Need at least 3 skills for accurate matching, got {len(user_skills)}."
        )
    # Join into a single "document" string so it can be
    # vectorized in the same vocabulary space as job roles.
    user_profile = " ".join(user_skills)

    print("\n" + "=" * 55)
    print("STEP 1: INGESTION")
    print("=" * 55)
    print(f"User skills received: {user_skills}")

    return user_profile


# ---------------------------------------------------------
# STEP 2: SCORING
# Bridging the Language Barrier: machines understand numbers,
# not words like "Python" or "Cloud". TF-IDF converts both the
# user profile and every job role into weighted numeric vectors
# within a SHARED vocabulary space, so they can be compared.
#
# TF-IDF rewards specific/rare terms ("Kubernetes") and
# penalizes generic/common ones ("and", "data") -- this is
# the upgrade over simple binary 1/0 overlap vectors.
#
# Cosine Similarity then measures the ANGLE between the user
# vector and each job vector -- it cares about ORIENTATION
# (direction of interest), not magnitude (profile length).
# This is why it beats Euclidean distance for this use case.
# ---------------------------------------------------------
def score_roles(df, user_profile: str):
    documents = df["required_skills"].tolist() + [user_profile]

    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(documents)

    # Last row = user vector, everything before = job role vectors
    user_vector = tfidf_matrix[-1]
    job_vectors = tfidf_matrix[:-1]

    similarity_scores = cosine_similarity(user_vector, job_vectors).flatten()

    print("\n" + "=" * 55)
    print("STEP 2: SCORING (Cosine Similarity)")
    print("=" * 55)
    print("Calculated similarity score for every job role.")

    return similarity_scores


# ---------------------------------------------------------
# STEP 3 & 4: SORTING + FILTERING
# Sort descending by score, then truncate to Top-N to
# prevent "choice overload" -- show only the best matches.
# ---------------------------------------------------------
def rank_and_filter(df, similarity_scores, top_n=3):
    results = df.copy()
    results["similarity_score"] = similarity_scores
    results = results.sort_values("similarity_score", ascending=False)

    print("\n" + "=" * 55)
    print("STEP 3: SORTING")
    print("=" * 55)
    print("Job roles ranked by relevance (highest first).")

    top_results = results.head(top_n)

    print("\n" + "=" * 55)
    print(f"STEP 4: FILTERING (Top {top_n})")
    print("=" * 55)

    return top_results


# ---------------------------------------------------------
# COLD START HANDLING (bonus, mentioned explicitly in PDF)
# If similarity scores are all zero, the user's skills don't
# overlap with our vocabulary at all -- a "User Cold Start".
# We fall back to showing the most generally common/trending
# roles instead of returning nothing.
# ---------------------------------------------------------
def handle_cold_start(top_results, df):
    if top_results["similarity_score"].max() == 0:
        print("\n⚠️  Cold Start detected: no overlap with known skills.")
        print("Falling back to trending/popular roles instead.\n")
        fallback = df.head(len(top_results)).copy()
        fallback["similarity_score"] = 0.0
        return fallback
    return top_results


def display_recommendations(top_results):
    print("\nYOUR TOP CAREER MATCHES:\n")
    for rank, (_, row) in enumerate(top_results.iterrows(), start=1):
        print(f"{rank}. {row['job_role']}  (match: {row['similarity_score']:.2%})")
        print(f"   Skills involved: {row['required_skills']}\n")


# ---------------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------------
def recommend(user_skills: list[str], top_n: int = 3):
    df = load_job_roles()
    user_profile = ingest_user_skills(user_skills)
    scores = score_roles(df, user_profile)
    top_results = rank_and_filter(df, scores, top_n=top_n)
    top_results = handle_cold_start(top_results, df)
    display_recommendations(top_results)
    return top_results


if __name__ == "__main__":
    # Example run -- matches the exact example from the PDF
    # (Slide: Executing the Tech Stack Recommender)
    sample_skills = ["Python", "Cloud Computing", "Automation"]
    recommend(sample_skills, top_n=3)
