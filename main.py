"""
main.py
-------
Integration entry point for the AI Job Market & Skill Gap Analyzer.

Runs the complete analysis pipeline and prints a structured summary
of key findings from all modules.  Does NOT launch the Streamlit app.

Usage:
    python main.py
    python main.py --skills "Python, SQL, Tableau"   # skill-gap demo
"""

import argparse
import os
import sys

import pandas as pd

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

CLEAN_DIR = os.path.join(os.path.dirname(__file__), "data", "cleaned")

def _load() -> tuple:
    """Load all three cleaned datasets.  Run pipeline first if missing."""
    paths = {
        "ds":  os.path.join(CLEAN_DIR, "ds_salaries_clean.csv"),
        "jid": os.path.join(CLEAN_DIR, "jobs_in_data_clean.csv"),
        "enr": os.path.join(CLEAN_DIR, "job_enriched_clean.csv"),
    }
    missing = [k for k, p in paths.items() if not os.path.exists(p)]
    if missing:
        print("Cleaned files not found. Running data_cleaning pipeline first...")
        from modules.data_cleaning import run_pipeline
        run_pipeline()

    ds  = pd.read_csv(paths["ds"])
    jid = pd.read_csv(paths["jid"])
    enr = pd.read_csv(paths["enr"])
    return ds, jid, enr


def _section(title: str) -> None:
    print("\n" + "=" * 65)
    print(f"  {title}")
    print("=" * 65)


def _fmt_usd(val) -> str:
    try:
        return f"${int(val):,}"
    except (TypeError, ValueError):
        return str(val)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(user_skills: str = "") -> None:
    print("\nAI-Powered Job Market & Skill Gap Analyzer")
    print("Phase 2 — Analysis Summary")
    print("-" * 65)

    ds, jid, enr = _load()

    # ------------------------------------------------------------------
    # EDA
    # ------------------------------------------------------------------
    _section("1. EXPLORATORY DATA ANALYSIS")

    from modules.eda import (
        total_job_postings, top_job_titles, top_job_categories,
        top_hiring_countries, experience_distribution,
        work_setting_distribution, work_type_distribution,
        remote_ratio_distribution, yearly_job_counts, yearly_salary_trend,
    )

    print(f"\n  Total job postings (2024 LinkedIn): {total_job_postings(enr):,}")

    print("\n  Top 10 Job Titles (Job Postings):")
    for _, row in top_job_titles(enr, 10).iterrows():
        print(f"    {row['label']:<50} {row['count']:>5}")

    print("\n  Top 10 Job Categories (jobs_in_data):")
    for _, row in top_job_categories(jid, 10).iterrows():
        print(f"    {row['label']:<50} {row['count']:>5}")

    print("\n  Top Hiring Countries:")
    for _, row in top_hiring_countries(enr, 5).iterrows():
        print(f"    {row['label']:<30} {row['count']:>6}")

    print("\n  Experience Distribution (ds_salaries):")
    for _, row in experience_distribution(ds).iterrows():
        print(f"    {row['label']:<15} {row['count']:>5}  ({row['pct']}%)")

    print("\n  Work Setting (jobs_in_data):")
    for _, row in work_setting_distribution(jid).iterrows():
        print(f"    {row['label']:<15} {row['count']:>5}  ({row['pct']}%)")

    print("\n  Job Type (Job Postings 2024):")
    for _, row in work_type_distribution(enr).iterrows():
        print(f"    {row['label']:<10} {row['count']:>6}  ({row['pct']}%)")

    print("\n  Yearly Job Count (jobs_in_data):")
    for _, row in yearly_job_counts(jid).iterrows():
        print(f"    {int(row['work_year'])}: {row['count']:,}")

    trends = yearly_salary_trend(ds, jid)
    print("\n  Yearly Median Salary — ds_salaries:")
    for _, row in trends["ds_salaries"].iterrows():
        print(f"    {int(row['work_year'])}: {_fmt_usd(row['median_usd'])}")
    print("\n  Yearly Median Salary — jobs_in_data:")
    for _, row in trends["jobs_in_data"].iterrows():
        print(f"    {int(row['work_year'])}: {_fmt_usd(row['median_usd'])}")

    # ------------------------------------------------------------------
    # Skill Analysis
    # ------------------------------------------------------------------
    _section("2. SKILL DEMAND ANALYSIS")

    from modules.skill_analysis import (
        top_skills, skills_by_category_summary, skills_by_experience_level,
        build_tfidf_model, skill_gap,
    )

    print("\n  Top 20 Most Demanded Skills:")
    for _, row in top_skills(enr, 20).iterrows():
        print(f"    {row['skill']:<35} {row['count']:>5}  ({row['pct']}%)")

    print("\n  Skill Category Breakdown:")
    for _, row in skills_by_category_summary(enr).iterrows():
        print(f"    {row['category']:<20} {row['count']:>7,}  ({row['pct']}%)")

    print("\n  Top Skills by Job Level (top 8):")
    pivot = skills_by_experience_level(enr, 8)
    if not pivot.empty:
        print(f"    {'Skill':<35}", end="")
        for col in pivot.columns:
            print(f"  {col:<12}", end="")
        print()
        for skill, row in pivot.iterrows():
            print(f"    {skill:<35}", end="")
            for col in pivot.columns:
                print(f"  {str(row[col]):<12}", end="")
            print()

    # Skill gap demo
    if user_skills:
        print(f"\n  Skill Gap for: '{user_skills}'")
        model = build_tfidf_model(enr)
        result = skill_gap(user_skills, enr, model=model, n_jobs=5, top_n_gap=10)
        print(f"  Your skills   : {result['user_skills']}")
        print(f"  Missing skills: {result['missing_skills']}")
        print(f"\n  Top 5 Matching Jobs:")
        display = result["matched_jobs"][["job_title", "company", "match_score"]].head(5)
        for _, r in display.iterrows():
            print(f"    [{r['match_score']}%] {r['job_title']} @ {r['company']}")

    # ------------------------------------------------------------------
    # Salary Analysis
    # ------------------------------------------------------------------
    _section("3. SALARY ANALYSIS")

    from modules.salary_analysis import (
        salary_overview, salary_by_experience,
        salary_by_company_size, salary_by_work_setting,
        salary_by_remote_ratio,
    )

    overview = salary_overview(ds, jid)
    for src, stats in overview.items():
        if stats:
            print(f"\n  {src}:")
            print(f"    Count : {stats['count']:,}")
            print(f"    Mean  : {_fmt_usd(stats['mean'])}")
            print(f"    Median: {_fmt_usd(stats['median'])}")
            print(f"    Range : {_fmt_usd(stats['min'])} – {_fmt_usd(stats['max'])}")

    print("\n  Salary by Experience (ds_salaries):")
    for _, row in salary_by_experience(ds, "ds_salaries").iterrows():
        print(f"    {row['label']:<15}  median={_fmt_usd(row['median_usd'])}  "
              f"mean={_fmt_usd(row['mean_usd'])}  n={int(row['count'])}")

    print("\n  Salary by Experience (jobs_in_data):")
    for _, row in salary_by_experience(jid, "jobs_in_data").iterrows():
        print(f"    {row['label']:<15}  median={_fmt_usd(row['median_usd'])}  "
              f"mean={_fmt_usd(row['mean_usd'])}  n={int(row['count'])}")

    print("\n  Salary by Company Size (ds_salaries):")
    for _, row in salary_by_company_size(ds, "ds_salaries").iterrows():
        print(f"    {row['label']:<5}  median={_fmt_usd(row['median_usd'])}  n={int(row['count'])}")

    print("\n  Salary by Work Setting (jobs_in_data):")
    for _, row in salary_by_work_setting(jid).iterrows():
        print(f"    {row['label']:<12}  median={_fmt_usd(row['median_usd'])}  n={int(row['count'])}")

    print("\n  Salary by Remote Ratio (ds_salaries):")
    for _, row in salary_by_remote_ratio(ds).iterrows():
        print(f"    {row['label']:<20}  median={_fmt_usd(row['median_usd'])}  n={int(row['count'])}")

    # ------------------------------------------------------------------
    # Visualization summary
    # ------------------------------------------------------------------
    _section("4. VISUALIZATION SUMMARY")
    viz_dir = os.path.join(os.path.dirname(__file__), "reports", "visualizations")
    if os.path.exists(viz_dir):
        charts = [f for f in os.listdir(viz_dir) if f.endswith(".html")]
        print(f"\n  {len(charts)} HTML charts saved in reports/visualizations/:")
        for c in sorted(charts):
            print(f"    - {c}")
    else:
        print("  reports/visualizations/ not found — run visualization export first.")

    _section("DONE")
    print("  Next step: run  streamlit run app.py  to launch the dashboard.\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI Job Market Analyzer — Analysis Runner")
    parser.add_argument(
        "--skills",
        type=str,
        default="",
        help='Comma-separated user skills for skill-gap demo, e.g. "Python, SQL, Tableau"',
    )
    args = parser.parse_args()
    main(user_skills=args.skills)
