"""
Interactive CLI for the Tech Stack Recommender.
Run this if you want to type in your own skills instead of
using the hardcoded example in recommender.py.
"""

from recommender import recommend

if __name__ == "__main__":
    print("=" * 55)
    print(" TECH STACK RECOMMENDER")
    print(" Enter at least 3 skills (comma-separated)")
    print("=" * 55)

    raw = input("\nYour skills (e.g. Python, SQL, Docker): ")
    skills = [s.strip() for s in raw.split(",") if s.strip()]

    try:
        recommend(skills, top_n=3)
    except ValueError as e:
        print(f"\nError: {e}")
        print("Please run again and enter at least 3 skills.")
