# Project 3: AI Recommendation Logic — Tech Stack Recommender

DecodeLabs Industrial Training Kit | AI Internship | Batch 2026

## Overview

A content-based recommendation engine that maps a user's raw skills to the
most relevant career paths (job roles), using **TF-IDF** vectorization and
**Cosine Similarity** — the same mathematical foundation behind real-world
recommendation systems like Netflix and Amazon.

This is **Project 3** of a 3-project internship series:
- **Project 1:** Rule-Based AI Chatbot — exact-match dictionary logic
- **Project 2:** Data Classification using KNN (Iris dataset)
- **Project 3 (this repo):** AI Recommendation Logic — similarity-based
  prediction

> **The conceptual shift:** Project 2 was about **passive classification**
> — sorting existing data into known categories. Project 3 is about
> **active prediction** — matching a user to relevant content *before*
> they explicitly ask for it. This is where AI starts driving real
> commercial value (it's literally how Netflix/Amazon retain users).

## Why Content-Based Filtering (not Collaborative)?

Recommendation systems generally split into two approaches:

| | Collaborative Filtering | Content-Based Filtering (used here) |
|---|---|---|
| Driven by | Community behavior ("users who liked X also liked Y") | Item attributes (skills, tags) |
| Needs | Massive historical interaction data | Just the item's own features |
| Cold start | Struggles with new items | Works immediately on new items |

This project uses Content-Based Filtering exclusively — it lets us build
an effective engine immediately, without needing thousands of past users.

## How It Works — The 4-Step Pipeline

1. **Ingestion** — capture the user's skills (minimum 3, for sufficient
   data density)
2. **Scoring** — convert both the user profile and every job role into
   TF-IDF weighted vectors, then calculate Cosine Similarity between them
3. **Sorting** — rank all job roles by similarity score, highest first
4. **Filtering** — truncate to the Top-N (default 3) so the user isn't
   overwhelmed with choices

### Why TF-IDF instead of simple binary (1/0) matching?

A simple approach just counts overlapping tags. But that treats generic
words ("software", "data") exactly the same as highly specific ones
("Kubernetes", "TensorFlow"). **TF-IDF** fixes this:

- **TF (Term Frequency):** how often a term appears within one item
- **IDF (Inverse Document Frequency):** penalizes terms that appear across
  *many* items (generic, low-signal words)

Multiplying TF × IDF means rare, descriptive skills carry more weight in
the similarity math than common ones.

### Why Cosine Similarity instead of Euclidean Distance?

Euclidean distance is sensitive to vector **magnitude** — a job role with
a huge skill list would seem "far" from a user even if every one of the
user's skills matches perfectly. Cosine Similarity instead measures the
**angle** between vectors, so it only cares about the *direction* (the
nature of the skills), not how many skills are listed.

```
cos(θ) = (A · B) / (||A|| ||B||)
```

- Score **1** → perfectly aligned (great match)
- Score **0** → no shared characteristics
- Score range here is 0–1 since TF-IDF only produces non-negative values

## Handling the Cold Start Problem

If a user's skills share zero overlap with any known job role's
vocabulary (e.g. they type "Cooking, Painting, Gardening"), all
similarity scores come back as 0. Instead of returning an empty/useless
result, the script falls back to displaying generally common/popular
roles — a basic version of the "Trending Fallback" strategy.

## Requirements

```
pandas
scikit-learn
```

Install with:
```bash
pip install -r requirements.txt
```

## How to Run

**Option 1 — Run the example built into the script:**
```bash
python recommender.py
```
This uses the example from the training material: `["Python", "Cloud Computing", "Automation"]`

**Option 2 — Interactive mode (enter your own skills):**
```bash
python interactive.py
```
You'll be prompted to type your skills, comma-separated.

## Sample Output

```
Input skills: ['Python', 'Cloud Computing', 'Automation']

YOUR TOP CAREER MATCHES:

1. Systems Administrator  (match: 51.33%)
   Skills involved: Linux Networking Automation Scripting Security Cloud Computing

2. Cloud Architect  (match: 45.87%)
   Skills involved: AWS Azure Cloud Computing Automation Kubernetes Networking Security

3. Site Reliability Engineer  (match: 43.48%)
   Skills involved: Kubernetes Docker Automation Monitoring Linux CI/CD Cloud Computing
```

## Dataset

`raw_skills.csv` contains 15 job roles, each mapped to its core required
skills (treated as the "items" in this recommendation engine):

Data Scientist, DevOps Engineer, Backend Developer, Frontend Developer,
Full Stack Developer, Cloud Architect, Machine Learning Engineer, Mobile
App Developer, Data Analyst, Cybersecurity Analyst, Database
Administrator, QA/Test Engineer, UI/UX Designer, Systems Administrator,
Site Reliability Engineer.

## Project Structure

```
recommendation-logic/
├── recommender.py     # Core recommendation engine
├── interactive.py      # CLI wrapper for custom input
├── raw_skills.csv      # Job roles dataset
├── requirements.txt    # Dependencies
└── README.md           # This file
```

## Key Concepts Demonstrated

- Content-based filtering
- TF-IDF feature extraction
- Cosine similarity scoring
- The 4-step recommendation pipeline (Ingestion → Scoring → Sorting → Filtering)
- Cold start handling with fallback logic
- Input validation

---
*Built as part of the DecodeLabs AI Engineering Internship.*
