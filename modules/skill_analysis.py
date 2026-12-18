"""
modules/skill_analysis.py
--------------------------
Skill demand extraction, frequency analysis, skill-gap computation,
and job recommendation using TF-IDF + cosine similarity.

This is the CORE module of the project.

Public API
----------
Data functions:
    extract_skills(enr)                     -> Series of all individual skills
    skill_frequency(enr, n)                 -> DataFrame[skill, count, pct]
    top_skills(enr, n)                      -> DataFrame[skill, count, pct]
    categorize_skills(enr)                  -> DataFrame[skill, count, category]
    skills_by_category_summary(enr)         -> DataFrame[category, count, pct]
    skills_by_job_category(enr_or_merged, n)-> DataFrame pivoting skill vs category
    skills_by_experience_level(merged, n)   -> DataFrame pivoting skill vs level
    cooccurring_skills(enr, top_n, min_cooc)-> DataFrame[skill_a, skill_b, count]

Skill-gap / recommendation:
    build_tfidf_model(enr)                  -> (vectorizer, matrix, enr_indexed)
    skill_gap(user_skills_str, enr, model, n_jobs, top_n_gap)
                                            -> dict with keys:
                                               matched_jobs, missing_skills,
                                               match_scores, user_skills

Chart functions (return plotly Figure):
    chart_top_skills(enr, n)
    chart_skill_categories(enr)
    chart_skills_by_level(merged, n)
    chart_cooccurrence(enr, top_n)
    chart_skill_gap(gap_result)
"""

import re
from collections import Counter
from itertools import combinations

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------------
# Skill categories  (keyword → category mapping)
# ---------------------------------------------------------------------------

SKILL_CATEGORIES = {
    "Programming": [
        "python", "r", "java", "scala", "c++", "c#", "julia", "go", "rust",
        "javascript", "typescript", "bash", "shell", "perl", "matlab", "swift",
        "kotlin", "ruby", "php",
    ],
    "Databases": [
        "sql", "mysql", "postgresql", "mongodb", "cassandra", "redis",
        "oracle", "sqlite", "nosql", "dynamodb", "bigquery", "snowflake",
        "redshift", "hive", "databricks",
    ],
    "Cloud": [
        "aws", "azure", "gcp", "google cloud", "cloud computing", "s3",
        "ec2", "lambda", "cloud", "kubernetes", "docker", "terraform",
        "airflow", "databricks",
    ],
    "AI / ML": [
        "machine learning", "deep learning", "nlp", "natural language processing",
        "computer vision", "tensorflow", "pytorch", "keras", "scikit", "xgboost",
        "lightgbm", "transformers", "bert", "llm", "generative ai", "ai",
        "neural network", "reinforcement learning", "mlops", "feature engineering",
        "model deployment", "mlflow", "kubeflow",
    ],
    "Data Engineering": [
        "spark", "hadoop", "kafka", "airflow", "etl", "data pipeline",
        "data engineering", "data warehousing", "dbt", "flink", "nifi",
        "data integration", "data transformation", "data modeling",
        "distributed computing",
    ],
    "Analytics & BI": [
        "tableau", "power bi", "looker", "data analysis", "data analytics",
        "data visualization", "statistics", "excel", "google analytics",
        "business intelligence", "bi", "data science", "analytics",
        "statistical modeling", "a/b testing", "experimentation",
        "exploratory data analysis", "reporting",
    ],
    "Soft Skills": [
        "communication", "teamwork", "collaboration", "leadership",
        "problem solving", "project management", "presentation",
        "critical thinking", "time management", "adaptability",
        "stakeholder management", "mentoring", "agile", "scrum",
    ],
}

# Build reverse lookup: normalised skill → category
_SKILL_TO_CAT = {}
for _cat, _skills in SKILL_CATEGORIES.items():
    for _s in _skills:
        _SKILL_TO_CAT[_s.lower()] = _cat


def _categorise_one(skill: str) -> str:
    """Return the category for a single skill name."""
    sl = skill.lower().strip()
    if sl in _SKILL_TO_CAT:
        return _SKILL_TO_CAT[sl]
    # Partial-match fallback
    for kw, cat in _SKILL_TO_CAT.items():
        if kw in sl or sl in kw:
            return cat
    return "Other"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _require(df: pd.DataFrame, col: str, fn: str) -> bool:
    if col not in df.columns:
        print(f"  [skill_analysis.{fn}] Warning: column '{col}' not found.")
        return False
    return True


def _normalise_skill(s: str) -> str:
    """Strip, lowercase, collapse multiple spaces."""
    s = s.strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def _explode_skills(enr: pd.DataFrame) -> pd.Series:
    """
    Split comma-separated job_skills column into a flat Series of
    normalised individual skill strings.
    """
    all_skills = []
    for row in enr["job_skills"].dropna():
        if row:
            all_skills.extend([_normalise_skill(s) for s in row.split(",") if s.strip()])
    return pd.Series(all_skills, name="skill")


# ---------------------------------------------------------------------------
# Data functions
# ---------------------------------------------------------------------------

def extract_skills(enr: pd.DataFrame) -> pd.Series:
    """
    Return a flat Series of all individual normalised skill strings
    extracted from the job_enriched dataset.
    """
    if not _require(enr, "job_skills", "extract_skills"):
        return pd.Series(dtype=str)
    return _explode_skills(enr)


def skill_frequency(enr: pd.DataFrame, n: int = None) -> pd.DataFrame:
    """
    Compute frequency of every skill.
    Returns DataFrame[skill, count, pct], sorted descending by count.
    """
    skills = extract_skills(enr)
    if skills.empty:
        return pd.DataFrame(columns=["skill", "count", "pct"])
    counts = skills.value_counts().reset_index()
    counts.columns = ["skill", "count"]
    counts["pct"] = (counts["count"] / counts["count"].sum() * 100).round(2)
    if n:
        counts = counts.head(n)
    return counts.reset_index(drop=True)


def top_skills(enr: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """Return top-N skills by frequency. Alias for skill_frequency(enr, n)."""
    return skill_frequency(enr, n)


def categorize_skills(enr: pd.DataFrame) -> pd.DataFrame:
    """
    Assign each skill to a category.
    Returns DataFrame[skill, count, category] for the full skill set.
    """
    freq = skill_frequency(enr)
    if freq.empty:
        return pd.DataFrame(columns=["skill", "count", "category"])
    freq["category"] = freq["skill"].apply(_categorise_one)
    return freq


def skills_by_category_summary(enr: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate skill counts by category.
    Returns DataFrame[category, count, pct] sorted descending.
    """
    cat_df = categorize_skills(enr)
    if cat_df.empty:
        return pd.DataFrame(columns=["category", "count", "pct"])
    grp = cat_df.groupby("category")["count"].sum().reset_index()
    grp = grp.sort_values("count", ascending=False).reset_index(drop=True)
    grp["pct"] = (grp["count"] / grp["count"].sum() * 100).round(1)
    return grp


def skills_by_job_category(enr: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """
    Compare top-N skills across job categories.
    Requires enr to have both 'job_skills' and 'job_category' columns.
    Returns a wide DataFrame: index=skill, columns=job_category, values=count.
    If 'job_category' is absent, returns empty DataFrame.
    """
    if not _require(enr, "job_skills", "skills_by_job_category"):
        return pd.DataFrame()
    if "job_category" not in enr.columns:
        # job_enriched has no job_category; return empty with note
        print("  [skill_analysis.skills_by_job_category] "
              "'job_category' not in enr — use a merged df or jid for this function.")
        return pd.DataFrame()

    rows = []
    for _, row in enr.iterrows():
        cat = row.get("job_category", None)
        skills_str = row.get("job_skills", "")
        if not skills_str or pd.isna(skills_str) or pd.isna(cat):
            continue
        for s in str(skills_str).split(","):
            s = _normalise_skill(s)
            if s:
                rows.append({"skill": s, "job_category": cat})

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    # get overall top-n skills to focus pivot
    top_n_skills = df["skill"].value_counts().head(n).index.tolist()
    df = df[df["skill"].isin(top_n_skills)]
    pivot = df.groupby(["skill", "job_category"]).size().unstack(fill_value=0)
    return pivot


def skills_by_experience_level(enr: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """
    Compare top-N skills across experience levels.
    Requires enr to have 'job_skills' and 'job_level'.
    Returns a wide DataFrame: index=skill, columns=job_level, values=count.
    """
    if not _require(enr, "job_skills", "skills_by_experience_level"):
        return pd.DataFrame()
    if "job_level" not in enr.columns:
        print("  [skill_analysis.skills_by_experience_level] 'job_level' not in df.")
        return pd.DataFrame()

    rows = []
    for _, row in enr.iterrows():
        level = row.get("job_level", None)
        skills_str = row.get("job_skills", "")
        if not skills_str or pd.isna(skills_str) or pd.isna(level):
            continue
        for s in str(skills_str).split(","):
            s = _normalise_skill(s)
            if s:
                rows.append({"skill": s, "job_level": level})

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    top_n_skills = df["skill"].value_counts().head(n).index.tolist()
    df = df[df["skill"].isin(top_n_skills)]
    pivot = df.groupby(["skill", "job_level"]).size().unstack(fill_value=0)
    return pivot


def cooccurring_skills(
    enr: pd.DataFrame,
    top_n: int = 20,
    min_cooc: int = 50,
) -> pd.DataFrame:
    """
    Identify skills that frequently appear together in the same job posting.
    Only considers the top_n most frequent skills to keep computation fast.

    Returns DataFrame[skill_a, skill_b, count] sorted descending.
    """
    if not _require(enr, "job_skills", "cooccurring_skills"):
        return pd.DataFrame(columns=["skill_a", "skill_b", "count"])

    # Determine top-n skills
    top_skill_set = set(top_skills(enr, top_n)["skill"].tolist())
    pair_counts: Counter = Counter()

    for row in enr["job_skills"].dropna():
        if not row:
            continue
        skills_in_row = list({
            _normalise_skill(s) for s in row.split(",")
            if _normalise_skill(s) in top_skill_set
        })
        for a, b in combinations(sorted(skills_in_row), 2):
            pair_counts[(a, b)] += 1

    if not pair_counts:
        return pd.DataFrame(columns=["skill_a", "skill_b", "count"])

    result = pd.DataFrame(
        [(a, b, c) for (a, b), c in pair_counts.items()],
        columns=["skill_a", "skill_b", "count"],
    )
    result = result[result["count"] >= min_cooc].sort_values("count", ascending=False)
    return result.reset_index(drop=True)


# ---------------------------------------------------------------------------
# TF-IDF skill-gap model
# ---------------------------------------------------------------------------

def build_tfidf_model(enr: pd.DataFrame):
    """
    Build a TF-IDF model over the job_skills corpus.

    Returns:
        vectorizer  : fitted TfidfVectorizer
        tfidf_matrix: sparse matrix (n_jobs × n_terms)
        enr_indexed : enr with valid job_skills, reset index
    """
    if not _require(enr, "job_skills", "build_tfidf_model"):
        return None, None, None

    # Only keep rows with non-empty skills
    valid = enr[enr["job_skills"].notna() & (enr["job_skills"] != "")].reset_index(drop=True)
    if valid.empty:
        return None, None, valid

    # Use comma as token separator — replace commas with spaces for TF-IDF
    corpus = valid["job_skills"].apply(
        lambda s: " ".join([_normalise_skill(sk).replace(" ", "_") for sk in s.split(",") if sk.strip()])
    )

    vectorizer = TfidfVectorizer(
        analyzer="word",
        token_pattern=r"[^\s]+",   # treat underscore-joined skill tokens as single terms
        min_df=2,
    )
    tfidf_matrix = vectorizer.fit_transform(corpus)
    return vectorizer, tfidf_matrix, valid


def skill_gap(
    user_skills_str: str,
    enr: pd.DataFrame,
    model=None,
    n_jobs: int = 10,
    top_n_gap: int = 15,
) -> dict:
    """
    Compute skill gap for a user's self-reported skills.

    Parameters
    ----------
    user_skills_str : str
        Comma-separated list of user's skills, e.g. "Python, SQL, Tableau"
    enr             : cleaned job_enriched DataFrame
    model           : optional pre-built (vectorizer, matrix, enr_indexed) tuple.
                      If None, builds it internally.
    n_jobs          : number of top matching jobs to return
    top_n_gap       : number of missing skills to surface

    Returns
    -------
    dict with keys:
        user_skills     : list[str]  — normalised user skills
        matched_jobs    : DataFrame  — top matching job postings
        match_scores    : list[float]
        missing_skills  : list[str]  — skills demanded but not in user list
        gap_df          : DataFrame[skill, count, in_top_jobs]
    """
    if not user_skills_str or not user_skills_str.strip():
        return {
            "user_skills": [],
            "matched_jobs": pd.DataFrame(),
            "match_scores": [],
            "missing_skills": [],
            "gap_df": pd.DataFrame(),
        }

    # Parse user skills
    user_skills = [_normalise_skill(s) for s in user_skills_str.split(",") if s.strip()]
    user_skills_set = set(user_skills)

    # Build or unpack model
    if model is None:
        vectorizer, tfidf_matrix, enr_valid = build_tfidf_model(enr)
    else:
        vectorizer, tfidf_matrix, enr_valid = model

    if vectorizer is None or tfidf_matrix is None:
        return {
            "user_skills": user_skills,
            "matched_jobs": pd.DataFrame(),
            "match_scores": [],
            "missing_skills": [],
            "gap_df": pd.DataFrame(),
        }

    # Vectorise user input using the same tokenisation
    user_doc = " ".join([s.replace(" ", "_") for s in user_skills])
    user_vec = vectorizer.transform([user_doc])

    # Cosine similarity
    sims = cosine_similarity(user_vec, tfidf_matrix).flatten()

    # Top matching jobs
    top_indices = sims.argsort()[::-1][:n_jobs]
    top_scores = sims[top_indices].tolist()
    matched = enr_valid.iloc[top_indices].copy()
    matched["match_score"] = [round(s * 100, 1) for s in top_scores]

    # Collect skills from top matching jobs
    demanded_counter: Counter = Counter()
    for _, row in matched.iterrows():
        for s in row["job_skills"].split(","):
            s = _normalise_skill(s)
            if s:
                demanded_counter[s] += 1

    # Missing skills = demanded but not in user's list
    missing = [
        (s, c) for s, c in demanded_counter.most_common(top_n_gap)
        if s not in user_skills_set
    ]
    missing_skills = [s for s, _ in missing]

    gap_df = pd.DataFrame(missing, columns=["skill", "count"])
    gap_df["in_top_jobs"] = gap_df["count"].astype(str) + f" / {len(matched)}"

    # Return only relevant columns from matched
    display_cols = [c for c in ["job_title", "company", "job_location", "job_type",
                                "job_level", "job_skills", "match_score", "job_link"]
                    if c in matched.columns]
    matched_display = matched[display_cols].reset_index(drop=True)

    return {
        "user_skills":    user_skills,
        "matched_jobs":   matched_display,
        "match_scores":   top_scores,
        "missing_skills": missing_skills,
        "gap_df":         gap_df,
    }


# ---------------------------------------------------------------------------
# Chart functions
# ---------------------------------------------------------------------------

CHART_COLORS = px.colors.qualitative.Set2


def chart_top_skills(enr: pd.DataFrame, n: int = 20) -> go.Figure:
    """Horizontal bar chart: Top N skills by frequency."""
    data = top_skills(enr, n)
    if data.empty:
        return go.Figure()
    data = data.sort_values("count")
    fig = px.bar(
        data,
        x="count",
        y="skill",
        orientation="h",
        title=f"Top {n} Most Demanded Skills (Job Postings 2024)",
        labels={"count": "Frequency", "skill": "Skill"},
        color="count",
        color_continuous_scale="Teal",
        text="count",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(coloraxis_showscale=False, yaxis_title="", margin=dict(l=10, r=10))
    return fig


def chart_skill_categories(enr: pd.DataFrame) -> go.Figure:
    """Pie chart: Skill category distribution."""
    data = skills_by_category_summary(enr)
    if data.empty:
        return go.Figure()
    fig = px.pie(
        data,
        names="category",
        values="count",
        title="Skill Category Distribution",
        color_discrete_sequence=CHART_COLORS,
        hole=0.3,
    )
    fig.update_traces(textinfo="percent+label")
    return fig


def chart_skills_by_level(enr: pd.DataFrame, n: int = 10) -> go.Figure:
    """
    Grouped bar chart: top-N skills split by job_level (Mid Senior / Associate).
    """
    pivot = skills_by_experience_level(enr, n)
    if pivot.empty:
        return go.Figure()

    fig = go.Figure()
    colors = px.colors.qualitative.Pastel
    for i, level in enumerate(pivot.columns):
        fig.add_trace(go.Bar(
            name=level,
            x=pivot.index.tolist(),
            y=pivot[level].tolist(),
            marker_color=colors[i % len(colors)],
        ))
    fig.update_layout(
        title=f"Top {n} Skills by Job Level",
        barmode="group",
        xaxis_title="Skill",
        yaxis_title="Count",
        xaxis_tickangle=-30,
    )
    return fig


def chart_cooccurrence(enr: pd.DataFrame, top_n: int = 15) -> go.Figure:
    """
    Horizontal bar chart: Most frequently co-occurring skill pairs.
    """
    data = cooccurring_skills(enr, top_n=top_n, min_cooc=30)
    if data.empty:
        return go.Figure()
    data = data.head(20)
    data["pair"] = data["skill_a"] + " + " + data["skill_b"]
    data = data.sort_values("count")
    fig = px.bar(
        data,
        x="count",
        y="pair",
        orientation="h",
        title="Most Frequently Co-occurring Skills",
        labels={"count": "Co-occurrence Count", "pair": "Skill Pair"},
        color="count",
        color_continuous_scale="Purples",
        text="count",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(coloraxis_showscale=False, yaxis_title="", margin=dict(l=10, r=10))
    return fig


def chart_skill_gap(gap_result: dict) -> go.Figure:
    """
    Horizontal bar chart: Missing skills from the skill-gap result.
    """
    gap_df = gap_result.get("gap_df", pd.DataFrame())
    if gap_df.empty:
        return go.Figure()
    data = gap_df.sort_values("count")
    fig = px.bar(
        data,
        x="count",
        y="skill",
        orientation="h",
        title="Your Skill Gap — Skills Demanded but Not in Your List",
        labels={"count": "Frequency in Top Matching Jobs", "skill": "Missing Skill"},
        color="count",
        color_continuous_scale="Reds",
        text="count",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(coloraxis_showscale=False, yaxis_title="", margin=dict(l=10, r=10))
    return fig


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import os
    BASE = os.path.join(os.path.dirname(__file__), "..")
    enr = pd.read_csv(os.path.join(BASE, "data/cleaned/job_enriched_clean.csv"))

    print("extract_skills sample (first 10):", extract_skills(enr).head(10).tolist())
    print("\ntop_skills (20):\n", top_skills(enr, 20).to_string(index=False))
    print("\nskills_by_category_summary:\n", skills_by_category_summary(enr).to_string(index=False))

    print("\nskills_by_experience_level pivot (top 10):")
    lvl_pivot = skills_by_experience_level(enr, 10)
    print(lvl_pivot.to_string() if not lvl_pivot.empty else "  (empty)")

    print("\ncooccurring_skills (top 15 skills, min_cooc=50):")
    cooc = cooccurring_skills(enr, top_n=15, min_cooc=50)
    print(cooc.head(10).to_string(index=False))

    # Skill gap
    print("\n--- Skill Gap Test ---")
    model = build_tfidf_model(enr)
    result = skill_gap("Python, SQL, Tableau", enr, model=model, n_jobs=5, top_n_gap=10)
    print("User skills  :", result["user_skills"])
    print("Missing skills:", result["missing_skills"])
    print("Top matched jobs:")
    print(result["matched_jobs"][["job_title", "company", "match_score"]].to_string(index=False))

    # Chart type checks
    import plotly.graph_objects as _go
    for fn_name, fig in [
        ("chart_top_skills",       chart_top_skills(enr)),
        ("chart_skill_categories", chart_skill_categories(enr)),
        ("chart_skills_by_level",  chart_skills_by_level(enr)),
        ("chart_cooccurrence",     chart_cooccurrence(enr)),
        ("chart_skill_gap",        chart_skill_gap(result)),
    ]:
        assert isinstance(fig, _go.Figure), f"{fn_name} did not return a Figure"
        print(f"  [OK] {fn_name}")

    # Empty data safety
    empty = pd.DataFrame()
    extract_skills(empty)
    top_skills(empty)
    build_tfidf_model(empty)
    skill_gap("Python, SQL", empty)
    print("\n  [OK] Empty DataFrame handled without crash")
    print("\nskill_analysis.py self-test PASSED.")
