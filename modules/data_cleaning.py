"""
modules/data_cleaning.py
------------------------
ETL pipeline for the AI Job Market & Skill Gap Analyzer.

Loads all five raw CSVs from data/, cleans and normalises each one,
checks overlap between the two salary datasets, and saves cleaned
versions to data/cleaned/.  Original files are NEVER modified.

Run directly:
    python modules/data_cleaning.py
Or import the public helpers:
    from modules.data_cleaning import load_cleaned_data
"""

import os
import re
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
CLEAN_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "cleaned")

RAW_FILES = {
    "ds_salaries":   os.path.join(RAW_DIR, "ds_salaries.csv"),
    "jobs_in_data":  os.path.join(RAW_DIR, "jobs_in_data.csv"),
    "job_postings":  os.path.join(RAW_DIR, "job_postings.csv"),
    "job_skills":    os.path.join(RAW_DIR, "job_skills.csv"),
    "job_summary":   os.path.join(RAW_DIR, "job_summary.csv"),
}

CLEAN_FILES = {
    "ds_salaries":    os.path.join(CLEAN_DIR, "ds_salaries_clean.csv"),
    "jobs_in_data":   os.path.join(CLEAN_DIR, "jobs_in_data_clean.csv"),
    "job_enriched":   os.path.join(CLEAN_DIR, "job_enriched_clean.csv"),
    "overlap_report": os.path.join(CLEAN_DIR, "salary_overlap_report.txt"),
}

# ---------------------------------------------------------------------------
# Mapping tables
# ---------------------------------------------------------------------------
EXPERIENCE_MAP = {
    "EN": "Entry-level",
    "MI": "Mid-level",
    "SE": "Senior",
    "EX": "Executive",
}

EMPLOYMENT_MAP = {
    "FT": "Full-time",
    "CT": "Contract",
    "FL": "Freelance",
    "PT": "Part-time",
}

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Lowercase column names, replace spaces/dashes with underscores."""
    df.columns = (
        df.columns.str.strip()
                  .str.lower()
                  .str.replace(r"[\s\-]+", "_", regex=True)
    )
    return df


def _strip_strings(df: pd.DataFrame) -> pd.DataFrame:
    """Strip leading/trailing whitespace from all string columns."""
    str_cols = df.select_dtypes(include="str").columns
    df[str_cols] = df[str_cols].apply(lambda s: s.str.strip())
    return df


def _print_section(title: str) -> None:
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def _before_after(label: str, before: int, after: int) -> None:
    removed = before - after
    pct = (removed / before * 100) if before else 0
    print(f"  {label}: {before:,} -> {after:,}  (removed {removed:,} / {pct:.1f}%)")


# ---------------------------------------------------------------------------
# ds_salaries.csv
# ---------------------------------------------------------------------------

def clean_ds_salaries() -> pd.DataFrame:
    _print_section("ds_salaries.csv")

    raw = pd.read_csv(RAW_FILES["ds_salaries"])
    print(f"  Raw shape : {raw.shape}")
    print(f"  Columns   : {list(raw.columns)}")
    print(f"  Missing   :\n{raw.isnull().sum().to_string()}")
    print(f"  Duplicates: {raw.duplicated().sum():,}")

    df = raw.copy()
    df = _normalise_columns(df)
    df = _strip_strings(df)

    # --- Decode abbreviations ---
    df["experience_level"] = df["experience_level"].map(EXPERIENCE_MAP).fillna(df["experience_level"])
    df["employment_type"]  = df["employment_type"].map(EMPLOYMENT_MAP).fillna(df["employment_type"])

    # --- Salary: ensure integer, drop non-positive ---
    before_salary = len(df)
    df["salary_in_usd"] = pd.to_numeric(df["salary_in_usd"], errors="coerce")
    df = df[df["salary_in_usd"] > 0].copy()
    _before_after("After removing non-positive salary_in_usd", before_salary, len(df))

    # --- Duplicates ---
    before_dup = len(df)
    df = df.drop_duplicates()
    _before_after("After removing exact duplicates", before_dup, len(df))

    # --- remote_ratio: keep as int, validate 0/50/100 ---
    df["remote_ratio"] = pd.to_numeric(df["remote_ratio"], errors="coerce").fillna(0).astype(int)
    invalid_remote = ~df["remote_ratio"].isin([0, 50, 100])
    if invalid_remote.any():
        print(f"  Warning: {invalid_remote.sum()} rows with unexpected remote_ratio values.")

    # --- work_year: keep as int ---
    df["work_year"] = pd.to_numeric(df["work_year"], errors="coerce").astype("Int64")

    # --- Normalise text fields ---
    df["job_title"] = df["job_title"].str.title()
    df["company_location"] = df["company_location"].str.upper()
    df["employee_residence"] = df["employee_residence"].str.upper()

    # --- Add source tag ---
    df["source"] = "ds_salaries"

    print(f"\n  Clean shape: {df.shape}")
    print(f"  Missing after cleaning:\n{df.isnull().sum().to_string()}")
    return df


# ---------------------------------------------------------------------------
# jobs_in_data.csv
# ---------------------------------------------------------------------------

def clean_jobs_in_data() -> pd.DataFrame:
    _print_section("jobs_in_data.csv")

    raw = pd.read_csv(RAW_FILES["jobs_in_data"])
    print(f"  Raw shape : {raw.shape}")
    print(f"  Columns   : {list(raw.columns)}")
    print(f"  Missing   :\n{raw.isnull().sum().to_string()}")
    print(f"  Duplicates: {raw.duplicated().sum():,}")

    df = raw.copy()
    df = _normalise_columns(df)
    df = _strip_strings(df)

    # --- Salary: ensure integer, drop non-positive ---
    before_salary = len(df)
    df["salary_in_usd"] = pd.to_numeric(df["salary_in_usd"], errors="coerce")
    df = df[df["salary_in_usd"] > 0].copy()
    _before_after("After removing non-positive salary_in_usd", before_salary, len(df))

    # --- Duplicates ---
    before_dup = len(df)
    df = df.drop_duplicates()
    _before_after("After removing exact duplicates", before_dup, len(df))

    # --- Normalise text fields ---
    df["job_title"] = df["job_title"].str.title()
    df["company_location"] = df["company_location"].str.title()
    df["employee_residence"] = df["employee_residence"].str.title()

    # experience_level already verbose in this file (Mid-level, Senior, etc.)
    # Harmonise casing to match ds_salaries after mapping
    exp_norm = {
        "mid-level": "Mid-level",
        "senior": "Senior",
        "entry-level": "Entry-level",
        "executive": "Executive",
    }
    df["experience_level"] = df["experience_level"].str.strip().apply(
        lambda x: exp_norm.get(str(x).lower(), x)
    )

    emp_norm = {
        "full-time": "Full-time",
        "part-time": "Part-time",
        "contract":  "Contract",
        "freelance": "Freelance",
    }
    df["employment_type"] = df["employment_type"].str.strip().apply(
        lambda x: emp_norm.get(str(x).lower(), x)
    )

    # --- work_year: keep as int ---
    df["work_year"] = pd.to_numeric(df["work_year"], errors="coerce").astype("Int64")

    # --- Add source tag ---
    df["source"] = "jobs_in_data"

    print(f"\n  Clean shape: {df.shape}")
    print(f"  Missing after cleaning:\n{df.isnull().sum().to_string()}")
    return df


# ---------------------------------------------------------------------------
# Salary overlap check
# ---------------------------------------------------------------------------

def check_salary_overlap(ds: pd.DataFrame, jid: pd.DataFrame) -> str:
    """
    Compare ds_salaries and jobs_in_data on shared key columns.
    Returns a summary string and writes a report to data/cleaned/.
    """
    _print_section("Salary Dataset Overlap Check")

    shared_cols = ["work_year", "job_title", "salary_in_usd", "experience_level", "company_location"]

    # Identify columns present in both (after normalisation)
    ds_cols  = [c for c in shared_cols if c in ds.columns]
    jid_cols = [c for c in shared_cols if c in jid.columns]
    common   = list(set(ds_cols) & set(jid_cols))

    print(f"  Columns used for overlap check: {common}")

    ds_keys  = ds[common].drop_duplicates()
    jid_keys = jid[common].drop_duplicates()

    # Merge to find exact key matches
    merged = pd.merge(ds_keys, jid_keys, on=common, how="inner")
    overlap_count = len(merged)

    report_lines = [
        "Salary Dataset Overlap Report",
        "=" * 50,
        f"ds_salaries unique key rows : {len(ds_keys):,}",
        f"jobs_in_data unique key rows: {len(jid_keys):,}",
        f"Exact overlapping key rows  : {overlap_count:,}",
        "",
    ]

    if overlap_count == 0:
        verdict = "SAFE TO UNION: No exact key overlap detected."
    elif overlap_count < 50:
        verdict = (
            f"LOW OVERLAP ({overlap_count} rows). Review before unioning. "
            "Recommend keeping datasets separate for salary analysis."
        )
    else:
        verdict = (
            f"SIGNIFICANT OVERLAP ({overlap_count} rows). "
            "Keep datasets SEPARATE to avoid double-counting."
        )

    report_lines += [verdict, "", "Conclusion for this project:"]
    report_lines += [
        "ds_salaries and jobs_in_data are treated as separate salary sources.",
        "Salary statistics are computed independently for each dataset.",
    ]

    report = "\n".join(report_lines)
    print(f"\n  {verdict}")

    os.makedirs(CLEAN_DIR, exist_ok=True)
    with open(CLEAN_FILES["overlap_report"], "w", encoding="utf-8") as fh:
        fh.write(report)
    print(f"  Overlap report saved -> {CLEAN_FILES['overlap_report']}")

    return verdict


# ---------------------------------------------------------------------------
# job_postings + job_skills + job_summary → enriched
# ---------------------------------------------------------------------------

def _parse_location(loc_series: pd.Series) -> pd.DataFrame:
    """
    Attempt to split 'City, ST' or 'City, Country' location strings.
    Returns a DataFrame with columns: job_city, job_state_or_region, job_country_raw.
    """
    def _split(loc):
        if pd.isna(loc) or str(loc).strip() == "":
            return ("Unknown", "", "Unknown")
        parts = [p.strip() for p in str(loc).split(",")]
        if len(parts) == 1:
            return (parts[0], "", "")
        elif len(parts) == 2:
            return (parts[0], parts[1], "")
        else:
            return (parts[0], parts[1], parts[-1])

    parsed = loc_series.apply(_split)
    result = pd.DataFrame(parsed.tolist(), columns=["job_city", "job_state_or_region", "job_country_raw"])
    return result


def clean_job_enriched() -> pd.DataFrame:
    _print_section("job_postings + job_skills + job_summary (enriched)")

    raw_postings = pd.read_csv(RAW_FILES["job_postings"])
    raw_skills   = pd.read_csv(RAW_FILES["job_skills"])
    raw_summary  = pd.read_csv(RAW_FILES["job_summary"])

    for name, df in [("job_postings", raw_postings),
                     ("job_skills",   raw_skills),
                     ("job_summary",  raw_summary)]:
        print(f"\n  {name}: shape={df.shape}, "
              f"missing={df.isnull().sum().sum()}, "
              f"duplicates={df.duplicated().sum()}")

    # --- Merge on job_link (all three are 100% aligned) ---
    df = raw_postings.merge(raw_skills, on="job_link", how="left")
    df = df.merge(raw_summary, on="job_link", how="left")
    print(f"\n  After merge: {df.shape}")

    df = _normalise_columns(df)
    df = _strip_strings(df)

    # --- Drop columns irrelevant to analysis ---
    drop_cols = ["last_processed_time", "last_status", "got_summary",
                 "got_ner", "is_being_worked"]
    drop_cols = [c for c in drop_cols if c in df.columns]
    df = df.drop(columns=drop_cols)

    # --- Missing: job_location (1 row) ---
    before_loc = df["job_location"].isna().sum()
    df["job_location"] = df["job_location"].fillna("Unknown")
    print(f"\n  Filled {before_loc} missing job_location with 'Unknown'")

    # --- Missing: job_skills (5 rows) ---
    before_skills = df["job_skills"].isna().sum()
    df["job_skills"] = df["job_skills"].fillna("")
    print(f"  Filled {before_skills} missing job_skills with empty string")

    # --- Parse job_location into components ---
    loc_parts = _parse_location(df["job_location"])
    df = pd.concat([df.reset_index(drop=True), loc_parts.reset_index(drop=True)], axis=1)

    # --- Normalise job_title ---
    df["job_title"] = df["job_title"].str.title()

    # --- Normalise job_level / job_type ---
    df["job_level"] = df["job_level"].str.strip().str.title()
    df["job_type"]  = df["job_type"].str.strip().str.title()

    # --- Normalise search_country ---
    df["search_country"] = df["search_country"].str.strip().str.title()

    # --- Parse first_seen as date ---
    df["first_seen"] = pd.to_datetime(df["first_seen"], errors="coerce").dt.date

    # --- Remove any true duplicates (same job_link appears twice) ---
    before_dup = len(df)
    df = df.drop_duplicates(subset=["job_link"])
    _before_after("After deduplicating on job_link", before_dup, len(df))

    # --- Skill list column: clean individual skills ---
    def _clean_skills(skills_str: str) -> str:
        if not skills_str:
            return ""
        skills = [s.strip() for s in skills_str.split(",") if s.strip()]
        return ", ".join(skills)

    df["job_skills"] = df["job_skills"].apply(_clean_skills)

    # --- Skill count column (useful for filtering) ---
    df["skill_count"] = df["job_skills"].apply(
        lambda x: len([s for s in x.split(",") if s.strip()]) if x else 0
    )

    print(f"\n  Clean shape: {df.shape}")
    print(f"  Missing after cleaning:\n{df.isnull().sum()[df.isnull().sum() > 0].to_string() or '  None'}")
    return df


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(verbose: bool = True) -> dict:
    """
    Run the full cleaning pipeline.
    Returns a dict with keys: ds_salaries, jobs_in_data, job_enriched.
    """
    os.makedirs(CLEAN_DIR, exist_ok=True)

    _print_section("STARTING DATA CLEANING PIPELINE")
    print(f"  Raw data dir  : {os.path.abspath(RAW_DIR)}")
    print(f"  Clean data dir: {os.path.abspath(CLEAN_DIR)}")

    # --- Clean individual datasets ---
    ds  = clean_ds_salaries()
    jid = clean_jobs_in_data()
    enr = clean_job_enriched()

    # --- Overlap check ---
    check_salary_overlap(ds, jid)

    # --- Save cleaned files ---
    _print_section("SAVING CLEANED FILES")

    ds.to_csv(CLEAN_FILES["ds_salaries"], index=False)
    print(f"  Saved: {CLEAN_FILES['ds_salaries']}  ({len(ds):,} rows)")

    jid.to_csv(CLEAN_FILES["jobs_in_data"], index=False)
    print(f"  Saved: {CLEAN_FILES['jobs_in_data']}  ({len(jid):,} rows)")

    enr.to_csv(CLEAN_FILES["job_enriched"], index=False)
    print(f"  Saved: {CLEAN_FILES['job_enriched']}  ({len(enr):,} rows)")

    # --- Summary ---
    _print_section("CLEANING SUMMARY")
    print(f"  {'Dataset':<25} {'Raw rows':>10} {'Clean rows':>12} {'Removed':>10}")
    print(f"  {'-'*60}")

    raw_ds  = len(pd.read_csv(RAW_FILES["ds_salaries"]))
    raw_jid = len(pd.read_csv(RAW_FILES["jobs_in_data"]))
    raw_enr = len(pd.read_csv(RAW_FILES["job_postings"]))

    for name, raw_n, clean_n in [
        ("ds_salaries",   raw_ds,  len(ds)),
        ("jobs_in_data",  raw_jid, len(jid)),
        ("job_enriched",  raw_enr, len(enr)),
    ]:
        removed = raw_n - clean_n
        print(f"  {name:<25} {raw_n:>10,} {clean_n:>12,} {removed:>10,}")

    print(f"\n  Total raw rows : {raw_ds + raw_jid + raw_enr:,}")
    print(f"  Total clean rows: {len(ds) + len(jid) + len(enr):,}")
    print(f"\n  Cleaned files are in: {os.path.abspath(CLEAN_DIR)}")
    print(f"  Original files in   : {os.path.abspath(RAW_DIR)}  (untouched)")

    # --- Remaining issues ---
    _print_section("REMAINING ISSUES / NOTES")
    remaining = []

    ds_missing = ds.isnull().sum().sum()
    jid_missing = jid.isnull().sum().sum()
    enr_missing_skills = (enr["job_skills"] == "").sum()

    if ds_missing:
        remaining.append(f"ds_salaries: {ds_missing} missing values remain (check salary/year columns)")
    if jid_missing:
        remaining.append(f"jobs_in_data: {jid_missing} missing values remain")
    if enr_missing_skills:
        remaining.append(f"job_enriched: {enr_missing_skills} rows have empty job_skills (expected; filled with '')")

    # job_summary NaN check
    enr_missing_summary = enr["job_summary"].isna().sum() if "job_summary" in enr.columns else 0
    if enr_missing_summary:
        remaining.append(f"job_enriched: {enr_missing_summary} rows have missing job_summary")

    overlap_path = CLEAN_FILES["overlap_report"]
    remaining.append(f"Salary overlap report: see {os.path.abspath(overlap_path)}")

    if remaining:
        for item in remaining:
            print(f"  - {item}")
    else:
        print("  No critical issues remain.")

    print()

    return {
        "ds_salaries":  ds,
        "jobs_in_data": jid,
        "job_enriched": enr,
    }


# ---------------------------------------------------------------------------
# Public loader (used by other modules)
# ---------------------------------------------------------------------------

def load_cleaned_data() -> dict:
    """
    Load already-cleaned CSVs from data/cleaned/.
    If they don't exist, run the pipeline first.
    Returns dict with keys: ds_salaries, jobs_in_data, job_enriched.
    """
    missing = [k for k, p in CLEAN_FILES.items()
               if k != "overlap_report" and not os.path.exists(p)]
    if missing:
        print(f"  Cleaned files not found ({missing}). Running pipeline...")
        return run_pipeline(verbose=False)

    return {
        "ds_salaries":  pd.read_csv(CLEAN_FILES["ds_salaries"]),
        "jobs_in_data": pd.read_csv(CLEAN_FILES["jobs_in_data"]),
        "job_enriched": pd.read_csv(CLEAN_FILES["job_enriched"]),
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_pipeline()
