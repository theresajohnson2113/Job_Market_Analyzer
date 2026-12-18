"""
modules/eda.py
--------------
Exploratory Data Analysis for the AI Job Market & Skill Gap Analyzer.

Provides pure-data functions that return DataFrames / dicts, and
companion chart functions that return Plotly Figure objects.

All functions accept a DataFrame parameter so callers (Streamlit app,
tests) control which dataset is used.  Missing-column errors are caught
gracefully.

Public API
----------
Data functions:
    total_job_postings(enr)
    top_job_titles(enr, n)
    top_job_categories(jid, n)
    top_hiring_locations(enr, n)
    top_hiring_countries(enr, n)
    experience_distribution(df)
    work_setting_distribution(jid)          # jobs_in_data
    work_type_distribution(enr)             # job_enriched  (Onsite/Hybrid/Remote)
    remote_ratio_distribution(ds)           # ds_salaries
    yearly_job_counts(jid)
    yearly_salary_trend(ds, jid)

Chart functions  (return plotly.graph_objects.Figure):
    chart_top_job_titles(enr, n)
    chart_top_categories(jid, n)
    chart_experience_distribution(df, source_label)
    chart_work_setting(jid)
    chart_work_type(enr)
    chart_remote_trend(ds)
    chart_yearly_jobs(jid)
    chart_yearly_salary(ds, jid)
    chart_top_countries(enr, n)
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _require(df: pd.DataFrame, col: str, fn: str) -> bool:
    """Return True if col exists, else print a warning and return False."""
    if col not in df.columns:
        print(f"  [eda.{fn}] Warning: column '{col}' not found. Skipping.")
        return False
    return True


def _safe_value_counts(df: pd.DataFrame, col: str, n: int) -> pd.DataFrame:
    """Return top-n value counts as a tidy DataFrame with 'label' and 'count'."""
    vc = df[col].dropna().value_counts().head(n).reset_index()
    vc.columns = ["label", "count"]
    return vc


# ---------------------------------------------------------------------------
# Data functions
# ---------------------------------------------------------------------------

def total_job_postings(enr: pd.DataFrame) -> int:
    """Return the number of rows in the enriched postings dataset."""
    return len(enr)


def top_job_titles(enr: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """
    Most demanded job titles from job_enriched.
    Returns DataFrame with columns ['label', 'count'].
    """
    if not _require(enr, "job_title", "top_job_titles"):
        return pd.DataFrame(columns=["label", "count"])
    return _safe_value_counts(enr, "job_title", n)


def top_job_categories(jid: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """
    Top job categories from jobs_in_data.
    Returns DataFrame with columns ['label', 'count'].
    """
    if not _require(jid, "job_category", "top_job_categories"):
        return pd.DataFrame(columns=["label", "count"])
    return _safe_value_counts(jid, "job_category", n)


def top_hiring_locations(enr: pd.DataFrame, n: int = 15) -> pd.DataFrame:
    """
    Top cities/locations (job_city) from job_enriched.
    Excludes 'Unknown' entries.
    Returns DataFrame with columns ['label', 'count'].
    """
    if not _require(enr, "job_city", "top_hiring_locations"):
        return pd.DataFrame(columns=["label", "count"])
    filtered = enr[enr["job_city"].str.strip().str.lower() != "unknown"]
    return _safe_value_counts(filtered, "job_city", n)


def top_hiring_countries(enr: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """
    Top hiring countries from search_country in job_enriched.
    Returns DataFrame with columns ['label', 'count'].
    """
    if not _require(enr, "search_country", "top_hiring_countries"):
        return pd.DataFrame(columns=["label", "count"])
    return _safe_value_counts(enr, "search_country", n)


def experience_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """
    Experience-level distribution from any dataset that has 'experience_level'.
    Returns DataFrame with columns ['label', 'count', 'pct'].
    """
    if not _require(df, "experience_level", "experience_distribution"):
        return pd.DataFrame(columns=["label", "count", "pct"])
    vc = df["experience_level"].dropna().value_counts().reset_index()
    vc.columns = ["label", "count"]
    vc["pct"] = (vc["count"] / vc["count"].sum() * 100).round(1)
    return vc


def work_setting_distribution(jid: pd.DataFrame) -> pd.DataFrame:
    """
    Remote / Hybrid / In-person distribution from jobs_in_data.
    Returns DataFrame with columns ['label', 'count', 'pct'].
    """
    if not _require(jid, "work_setting", "work_setting_distribution"):
        return pd.DataFrame(columns=["label", "count", "pct"])
    vc = jid["work_setting"].dropna().value_counts().reset_index()
    vc.columns = ["label", "count"]
    vc["pct"] = (vc["count"] / vc["count"].sum() * 100).round(1)
    return vc


def work_type_distribution(enr: pd.DataFrame) -> pd.DataFrame:
    """
    Onsite / Hybrid / Remote distribution from job_enriched (job_type column).
    Returns DataFrame with columns ['label', 'count', 'pct'].
    """
    if not _require(enr, "job_type", "work_type_distribution"):
        return pd.DataFrame(columns=["label", "count", "pct"])
    vc = enr["job_type"].dropna().value_counts().reset_index()
    vc.columns = ["label", "count"]
    vc["pct"] = (vc["count"] / vc["count"].sum() * 100).round(1)
    return vc


def remote_ratio_distribution(ds: pd.DataFrame) -> pd.DataFrame:
    """
    Remote ratio (0 / 50 / 100) distribution from ds_salaries.
    Maps to labels: Onsite (0), Hybrid (50), Remote (100).
    Returns DataFrame with columns ['label', 'count', 'pct'].
    """
    if not _require(ds, "remote_ratio", "remote_ratio_distribution"):
        return pd.DataFrame(columns=["label", "count", "pct"])
    label_map = {0: "Onsite (0%)", 50: "Hybrid (50%)", 100: "Remote (100%)"}
    vc = ds["remote_ratio"].map(label_map).value_counts().reset_index()
    vc.columns = ["label", "count"]
    vc["pct"] = (vc["count"] / vc["count"].sum() * 100).round(1)
    return vc


def yearly_job_counts(jid: pd.DataFrame) -> pd.DataFrame:
    """
    Year-wise job count from jobs_in_data.
    Returns DataFrame with columns ['work_year', 'count'].
    """
    if not _require(jid, "work_year", "yearly_job_counts"):
        return pd.DataFrame(columns=["work_year", "count"])
    vc = jid["work_year"].dropna().value_counts().sort_index().reset_index()
    vc.columns = ["work_year", "count"]
    return vc


def yearly_salary_trend(ds: pd.DataFrame, jid: pd.DataFrame) -> dict:
    """
    Year-wise median and mean salary from ds_salaries and jobs_in_data
    independently (never combined).

    Returns:
        {
          "ds_salaries":  DataFrame[work_year, median_usd, mean_usd],
          "jobs_in_data": DataFrame[work_year, median_usd, mean_usd],
        }
    """
    result = {}
    for label, df in [("ds_salaries", ds), ("jobs_in_data", jid)]:
        if "work_year" in df.columns and "salary_in_usd" in df.columns:
            grp = (
                df.groupby("work_year")["salary_in_usd"]
                  .agg(median_usd="median", mean_usd="mean")
                  .round(0)
                  .reset_index()
            )
            result[label] = grp
        else:
            result[label] = pd.DataFrame(columns=["work_year", "median_usd", "mean_usd"])
    return result


# ---------------------------------------------------------------------------
# Chart functions
# ---------------------------------------------------------------------------

CHART_COLORS = px.colors.qualitative.Set2


def chart_top_job_titles(enr: pd.DataFrame, n: int = 10) -> go.Figure:
    """Horizontal bar chart: Top N job titles by posting count."""
    data = top_job_titles(enr, n)
    if data.empty:
        return go.Figure()
    data = data.sort_values("count")
    fig = px.bar(
        data,
        x="count",
        y="label",
        orientation="h",
        title=f"Top {n} Most Demanded Job Titles",
        labels={"count": "Number of Postings", "label": "Job Title"},
        color="count",
        color_continuous_scale="Blues",
        text="count",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(coloraxis_showscale=False, yaxis_title="", margin=dict(l=10, r=10))
    return fig


def chart_top_categories(jid: pd.DataFrame, n: int = 10) -> go.Figure:
    """Horizontal bar chart: Top N job categories."""
    data = top_job_categories(jid, n)
    if data.empty:
        return go.Figure()
    data = data.sort_values("count")
    fig = px.bar(
        data,
        x="count",
        y="label",
        orientation="h",
        title=f"Top {n} Job Categories (jobs_in_data)",
        labels={"count": "Number of Records", "label": "Job Category"},
        color="count",
        color_continuous_scale="Teal",
        text="count",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(coloraxis_showscale=False, yaxis_title="", margin=dict(l=10, r=10))
    return fig


def chart_experience_distribution(df: pd.DataFrame, source_label: str = "") -> go.Figure:
    """Pie chart: Experience-level distribution."""
    data = experience_distribution(df)
    if data.empty:
        return go.Figure()
    fig = px.pie(
        data,
        names="label",
        values="count",
        title=f"Experience Level Distribution{' — ' + source_label if source_label else ''}",
        color_discrete_sequence=CHART_COLORS,
        hole=0.35,
    )
    fig.update_traces(textinfo="percent+label")
    return fig


def chart_work_setting(jid: pd.DataFrame) -> go.Figure:
    """Bar chart: Remote / Hybrid / In-person split from jobs_in_data."""
    data = work_setting_distribution(jid)
    if data.empty:
        return go.Figure()
    fig = px.bar(
        data,
        x="label",
        y="count",
        title="Work Setting Distribution (jobs_in_data)",
        labels={"count": "Number of Records", "label": "Work Setting"},
        color="label",
        color_discrete_sequence=CHART_COLORS,
        text="pct",
    )
    fig.update_traces(texttemplate="%{text}%", textposition="outside")
    fig.update_layout(showlegend=False, xaxis_title="")
    return fig


def chart_work_type(enr: pd.DataFrame) -> go.Figure:
    """Bar chart: Onsite / Hybrid / Remote from job_enriched."""
    data = work_type_distribution(enr)
    if data.empty:
        return go.Figure()
    fig = px.bar(
        data,
        x="label",
        y="count",
        title="Job Type Distribution (Job Postings 2024)",
        labels={"count": "Number of Postings", "label": "Job Type"},
        color="label",
        color_discrete_sequence=CHART_COLORS,
        text="pct",
    )
    fig.update_traces(texttemplate="%{text}%", textposition="outside")
    fig.update_layout(showlegend=False, xaxis_title="")
    return fig


def chart_remote_trend(ds: pd.DataFrame) -> go.Figure:
    """Stacked bar: Remote / Hybrid / Onsite share by year (ds_salaries)."""
    if not _require(ds, "remote_ratio", "chart_remote_trend"):
        return go.Figure()
    label_map = {0: "Onsite", 50: "Hybrid", 100: "Remote"}
    df = ds[["work_year", "remote_ratio"]].copy()
    df["work_type"] = df["remote_ratio"].map(label_map)
    pivot = (
        df.groupby(["work_year", "work_type"])
          .size()
          .reset_index(name="count")
    )
    fig = px.bar(
        pivot,
        x="work_year",
        y="count",
        color="work_type",
        barmode="stack",
        title="Remote / Hybrid / Onsite Trend by Year (ds_salaries)",
        labels={"count": "Number of Records", "work_year": "Year", "work_type": "Work Type"},
        color_discrete_sequence=CHART_COLORS,
    )
    fig.update_layout(xaxis=dict(tickmode="array", tickvals=ds["work_year"].unique().tolist()))
    return fig


def chart_yearly_jobs(jid: pd.DataFrame) -> go.Figure:
    """Line chart: Year-wise job count (jobs_in_data)."""
    data = yearly_job_counts(jid)
    if data.empty:
        return go.Figure()
    fig = px.line(
        data,
        x="work_year",
        y="count",
        title="Year-wise Job Count (jobs_in_data)",
        labels={"count": "Number of Records", "work_year": "Year"},
        markers=True,
    )
    fig.update_traces(line_color="#2563eb", marker_size=8)
    fig.update_layout(xaxis=dict(tickmode="array", tickvals=data["work_year"].tolist()))
    return fig


def chart_yearly_salary(ds: pd.DataFrame, jid: pd.DataFrame) -> go.Figure:
    """
    Multi-line chart: Median salary by year for ds_salaries and jobs_in_data
    plotted on the same axes for comparison — explicitly labelled as separate sources.
    """
    trends = yearly_salary_trend(ds, jid)
    fig = go.Figure()
    colors = {"ds_salaries": "#2563eb", "jobs_in_data": "#16a34a"}
    for label, df in trends.items():
        if df.empty:
            continue
        fig.add_trace(go.Scatter(
            x=df["work_year"],
            y=df["median_usd"],
            mode="lines+markers",
            name=label,
            line=dict(color=colors[label], width=2),
            marker=dict(size=8),
        ))
    fig.update_layout(
        title="Year-wise Median Salary Trend (USD) — Two Independent Sources",
        xaxis_title="Year",
        yaxis_title="Median Salary (USD)",
        legend_title="Dataset",
    )
    return fig


def chart_top_countries(enr: pd.DataFrame, n: int = 10) -> go.Figure:
    """Horizontal bar chart: Top N hiring countries from job_enriched."""
    data = top_hiring_countries(enr, n)
    if data.empty:
        return go.Figure()
    data = data.sort_values("count")
    fig = px.bar(
        data,
        x="count",
        y="label",
        orientation="h",
        title=f"Top {n} Hiring Countries (Job Postings 2024)",
        labels={"count": "Number of Postings", "label": "Country"},
        color="count",
        color_continuous_scale="Oranges",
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
    ds  = pd.read_csv(os.path.join(BASE, "data/cleaned/ds_salaries_clean.csv"))
    jid = pd.read_csv(os.path.join(BASE, "data/cleaned/jobs_in_data_clean.csv"))
    enr = pd.read_csv(os.path.join(BASE, "data/cleaned/job_enriched_clean.csv"))

    print("total_job_postings:", total_job_postings(enr))
    print("\ntop_job_titles:\n", top_job_titles(enr).to_string(index=False))
    print("\ntop_job_categories:\n", top_job_categories(jid).to_string(index=False))
    print("\ntop_hiring_countries:\n", top_hiring_countries(enr).to_string(index=False))
    print("\nexperience_distribution (ds_salaries):\n", experience_distribution(ds).to_string(index=False))
    print("\nwork_setting_distribution (jid):\n", work_setting_distribution(jid).to_string(index=False))
    print("\nwork_type_distribution (enr):\n", work_type_distribution(enr).to_string(index=False))
    print("\nremote_ratio_distribution (ds):\n", remote_ratio_distribution(ds).to_string(index=False))
    print("\nyearly_job_counts:\n", yearly_job_counts(jid).to_string(index=False))
    trends = yearly_salary_trend(ds, jid)
    print("\nyearly_salary_trend ds_salaries:\n", trends["ds_salaries"].to_string(index=False))
    print("\nyearly_salary_trend jobs_in_data:\n", trends["jobs_in_data"].to_string(index=False))

    # Verify charts return Figure objects
    import plotly.graph_objects as _go
    for fn_name, fig in [
        ("chart_top_job_titles",       chart_top_job_titles(enr)),
        ("chart_top_categories",       chart_top_categories(jid)),
        ("chart_experience_distribution", chart_experience_distribution(ds, "ds_salaries")),
        ("chart_work_setting",         chart_work_setting(jid)),
        ("chart_work_type",            chart_work_type(enr)),
        ("chart_remote_trend",         chart_remote_trend(ds)),
        ("chart_yearly_jobs",          chart_yearly_jobs(jid)),
        ("chart_yearly_salary",        chart_yearly_salary(ds, jid)),
        ("chart_top_countries",        chart_top_countries(enr)),
    ]:
        assert isinstance(fig, _go.Figure), f"{fn_name} did not return a Figure"
        print(f"  [OK] {fn_name}")

    # Empty-data safety check
    empty = pd.DataFrame()
    total_job_postings(empty)
    top_job_titles(empty)
    work_setting_distribution(empty)
    print("\n  [OK] Empty DataFrame handled without crash")
    print("\neda.py self-test PASSED.")
