"""
tests/test_skill_analysis_phase35.py
Phase 3.5 — Validation of cooccurring_skills, build_tfidf_model, skill_gap
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import numpy as np
import time
import traceback

from modules.skill_analysis import (
    cooccurring_skills, build_tfidf_model, skill_gap,
    chart_cooccurrence, chart_skill_gap,
)
import plotly.graph_objects as go

PASS = 0
FAIL = 0


def chk(label, fn):
    global PASS, FAIL
    t0 = time.time()
    try:
        result = fn()
        elapsed = time.time() - t0
        PASS += 1
        print(f"  OK   [{elapsed:.2f}s] {label}")
        return result
    except Exception as e:
        elapsed = time.time() - t0
        FAIL += 1
        print(f"  FAIL [{elapsed:.2f}s] {label}: {e}")
        traceback.print_exc()
        return None


# ---------------------------------------------------------------------------
# Load real data
# ---------------------------------------------------------------------------
enr = pd.read_csv("data/cleaned/job_enriched_clean.csv")


# ===========================================================================
# SECTION 1: cooccurring_skills
# ===========================================================================
print()
print("=== cooccurring_skills ===")


def t_cooc_full():
    r = cooccurring_skills(enr, top_n=15, min_cooc=100)
    assert isinstance(r, pd.DataFrame)
    assert list(r.columns) == ["skill_a", "skill_b", "count"]
    assert (r["count"] >= 100).all(), "min_cooc filter failed"
    assert r["count"].is_monotonic_decreasing, "not sorted descending"
    top = r.iloc[0]
    print(f"      rows={len(r)}, top pair: {top['skill_a']} + {top['skill_b']} = {top['count']}")
    return r


cooc_result = chk("cooccurring_skills (full data, top_n=15, min_cooc=100)", t_cooc_full)


def t_cooc_small():
    mini = pd.DataFrame({"job_skills": [
        "python, sql, aws",
        "python, sql, tableau",
        "python, r, sql",
        "aws, sql, r",
    ]})
    r = cooccurring_skills(mini, top_n=10, min_cooc=1)
    assert isinstance(r, pd.DataFrame)
    assert (r["skill_a"] != r["skill_b"]).all(), "self-pair found"
    pairs = set(zip(r["skill_a"], r["skill_b"]))
    for a, b in pairs:
        assert (b, a) not in pairs, f"duplicate reverse pair: ({b},{a})"
    # python+sql appears in rows 0, 1, 2 => count 3
    pysql = r[(r["skill_a"] == "python") & (r["skill_b"] == "sql")]
    assert len(pysql) == 1 and pysql.iloc[0]["count"] == 3, f"python+sql count wrong: {pysql}"
    print(f"      pairs found: {len(r)}")
    print(r.to_string(index=False))
    return r


chk("cooccurring_skills (small synthetic, verify pair correctness)", t_cooc_small)
chk("cooccurring_skills (empty df)", lambda: cooccurring_skills(pd.DataFrame()))


def t_cooc_nulls():
    null_df = pd.DataFrame({"job_skills": [None, np.nan, ""]})
    r = cooccurring_skills(null_df, top_n=5, min_cooc=1)
    assert isinstance(r, pd.DataFrame)
    assert len(r) == 0
    return r


chk("cooccurring_skills (all null/empty skills)", t_cooc_nulls)


def t_cooc_single():
    single = pd.DataFrame({"job_skills": ["python", "sql", "aws", "python"]})
    r = cooccurring_skills(single, top_n=5, min_cooc=1)
    assert len(r) == 0, f"expected 0 pairs, got {len(r)}"
    return r


chk("cooccurring_skills (single-skill rows, expect 0 pairs)", t_cooc_single)


def t_cooc_mincooc():
    mini = pd.DataFrame({"job_skills": ["python, sql", "aws, r"]})
    r = cooccurring_skills(mini, top_n=10, min_cooc=5)
    assert len(r) == 0, f"expected 0 above threshold, got {len(r)}"
    return r


chk("cooccurring_skills (min_cooc threshold eliminates all)", t_cooc_mincooc)
chk("chart_cooccurrence (real data)", lambda: chart_cooccurrence(enr, top_n=15))
chk("chart_cooccurrence (empty df)", lambda: chart_cooccurrence(pd.DataFrame()))


# ===========================================================================
# SECTION 2: build_tfidf_model
# ===========================================================================
print()
print("=== build_tfidf_model ===")


def t_tfidf_full():
    vec, mat, valid = build_tfidf_model(enr)
    assert vec is not None, "vectorizer is None"
    assert mat is not None, "matrix is None"
    assert mat.shape[0] == len(valid), f"row mismatch: {mat.shape[0]} vs {len(valid)}"
    vocab_size = len(vec.vocabulary_)
    assert mat.data.min() >= 0, "negative TF-IDF values"
    print(f"      rows={mat.shape[0]}, vocab={vocab_size}, nnz={mat.nnz}")
    sample = list(vec.vocabulary_.keys())[:5]
    print(f"      sample vocab: {sample}")
    return vec, mat, valid


model = chk("build_tfidf_model (full dataset)", t_tfidf_full)


def t_tfidf_small():
    mini = pd.DataFrame({"job_skills": [
        "Python, SQL, AWS",
        "Python, R, Tableau",
        "SQL, Spark, Hadoop",
        "Python, Machine Learning, TensorFlow",
    ]})
    vec, mat, valid = build_tfidf_model(mini)
    assert vec is not None
    assert mat.shape == (4, len(vec.vocabulary_))
    assert "python" in vec.vocabulary_, "python not in vocabulary"
    # tensorflow appears in only 1 doc -> filtered by min_df=2
    assert "tensorflow" not in vec.vocabulary_, "tensorflow should be filtered by min_df=2"
    print(f"      vocab: {sorted(vec.vocabulary_.keys())}")
    return vec, mat, valid


chk("build_tfidf_model (small corpus, verify vocab + min_df=2)", t_tfidf_small)
chk("build_tfidf_model (empty df)", lambda: build_tfidf_model(pd.DataFrame()))


def t_tfidf_all_empty():
    df = pd.DataFrame({"job_skills": ["", "", None]})
    vec, mat, valid = build_tfidf_model(df)
    assert vec is None or mat is None or len(valid) == 0
    return None


chk("build_tfidf_model (all empty/null skills)", t_tfidf_all_empty)
chk("build_tfidf_model (missing column)", lambda: build_tfidf_model(pd.DataFrame({"other": [1, 2]})))


def t_tfidf_transform():
    if model is None:
        return None
    vec, mat, valid = model
    test_doc = "python sql"
    v = vec.transform([test_doc])
    assert v.shape == (1, mat.shape[1]), f"transform shape mismatch: {v.shape}"
    return v


chk("build_tfidf_model (transform new doc, shape check)", t_tfidf_transform)


def t_tfidf_unknown_term():
    if model is None:
        return None
    vec, mat, valid = model
    v = vec.transform(["xyznonexistentterm123"])
    assert v.shape[1] == mat.shape[1]
    assert v.nnz == 0, f"expected 0 non-zeros for unknown term, got {v.nnz}"
    print("      unknown term -> all-zero vector: correct")
    return v


chk("build_tfidf_model (unknown term -> all-zero vector)", t_tfidf_unknown_term)


# ===========================================================================
# SECTION 3: skill_gap
# ===========================================================================
print()
print("=== skill_gap ===")

print("  Building TF-IDF model for skill_gap tests...")
t0 = time.time()
sg_model = build_tfidf_model(enr)
print(f"  Model built in {time.time() - t0:.2f}s")


def t_gap_normal():
    r = skill_gap("Python, SQL, Tableau", enr, model=sg_model, n_jobs=5, top_n_gap=10)
    assert isinstance(r, dict)
    assert set(r.keys()) == {"user_skills", "matched_jobs", "match_scores", "missing_skills", "gap_df"}
    assert r["user_skills"] == ["python", "sql", "tableau"]
    assert len(r["matched_jobs"]) <= 5
    assert all(0 <= s <= 1.0 for s in r["match_scores"]), f"scores out of range: {r['match_scores']}"
    # Missing skills must NOT include user's normalised skills
    user_set = {"python", "sql", "tableau"}
    for s in r["missing_skills"]:
        assert s not in user_set, f"{s} is in user skills but listed as missing"
    print(f"      user_skills={r['user_skills']}")
    print(f"      missing (top 5)={r['missing_skills'][:5]}")
    print(f"      match_scores={[round(s, 3) for s in r['match_scores']]}")
    return r


gap_result = chk("skill_gap (normal: Python, SQL, Tableau)", t_gap_normal)


def t_gap_many():
    many = "python, sql, machine learning, aws, tableau, data analysis, java, spark, communication"
    r = skill_gap(many, enr, model=sg_model, n_jobs=5, top_n_gap=10)
    user_set = {s.strip().lower() for s in many.split(",")}
    for s in r["missing_skills"]:
        assert s not in user_set, f"{s} in user skills but listed as missing"
    print(f"      missing with broad profile: {r['missing_skills'][:5]}")
    return r


chk("skill_gap (broad skill set, no user skill in missing)", t_gap_many)


def t_gap_empty_input():
    r = skill_gap("", enr, model=sg_model)
    assert r["user_skills"] == []
    assert r["matched_jobs"].empty
    assert r["missing_skills"] == []
    return r


chk("skill_gap (empty input string)", t_gap_empty_input)


def t_gap_whitespace():
    r = skill_gap("   ", enr, model=sg_model)
    assert r["user_skills"] == []
    return r


chk("skill_gap (whitespace-only input)", t_gap_whitespace)


def t_gap_oov():
    r = skill_gap("xyzfaketool999, anothernonexistent", enr, model=sg_model, n_jobs=3, top_n_gap=5)
    assert isinstance(r["matched_jobs"], pd.DataFrame)
    assert isinstance(r["missing_skills"], list)
    print(f"      OOV: {len(r['matched_jobs'])} jobs returned, scores={[round(s, 3) for s in r['match_scores']]}")
    return r


chk("skill_gap (all OOV skills -> no crash)", t_gap_oov)
chk("skill_gap (empty enr df)", lambda: skill_gap("Python, SQL", pd.DataFrame(), model=None))


def t_gap_nan_in_skills():
    mini = pd.DataFrame({"job_skills": ["python, sql, aws", np.nan, "python, r, tableau", "", "sql, spark"]})
    r = skill_gap("python", mini, model=None, n_jobs=3, top_n_gap=5)
    assert isinstance(r["matched_jobs"], pd.DataFrame)
    return r


chk("skill_gap (NaN in job_skills of small df, no crash)", t_gap_nan_in_skills)


def t_gap_no_prebuilt():
    mini = pd.DataFrame({
        "job_skills":    ["python, sql", "python, aws", "sql, tableau", "python, sql, spark"],
        "job_title":     ["DE", "DA", "BI", "DS"],
        "company":       ["A", "B", "C", "D"],
        "job_location":  ["NY", "NY", "NY", "NY"],
        "job_type":      ["Onsite"] * 4,
        "job_level":     ["Senior"] * 4,
        "job_link":      [str(i) for i in range(4)],
    })
    r = skill_gap("python", mini, model=None, n_jobs=2, top_n_gap=3)
    assert isinstance(r["matched_jobs"], pd.DataFrame)
    assert "python" not in r["missing_skills"], "python wrongly in missing skills"
    return r


chk("skill_gap (model=None auto-build path, tiny df)", t_gap_no_prebuilt)


def t_gap_chart():
    if gap_result is None:
        return go.Figure()
    fig = chart_skill_gap(gap_result)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) > 0
    return fig


chk("chart_skill_gap (from real gap result)", t_gap_chart)
chk("chart_skill_gap (empty gap result)", lambda: chart_skill_gap({"gap_df": pd.DataFrame()}))


# ===========================================================================
# SUMMARY
# ===========================================================================
print()
print(f"=== SUMMARY: {PASS} passed, {FAIL} failed ===")
