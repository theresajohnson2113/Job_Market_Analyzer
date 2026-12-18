"""
modules/salary_analysis.py
--------------------------
Salary statistics and trend analysis for the AI Job Market Analyzer.

ds_salaries and jobs_in_data are ALWAYS kept separate.
Statistics are computed independently for each source and labelled
accordingly.  They are never combined unless the caller explicitly
requests a comparison view.

Public API
----------
Data functions:
    salary_overview(ds, jid)
    salary_by_job_title(df, n, source_label)
    salary_by_experience(df, source_label)
    salary_by_company_size(df, source_label)
    salary_by_country(df, country_col, n, source_label)
    salary_by_work_setting(jid)
    salary_by_remote_ratio(ds)
    yearly_salary_trend(df, source_label)
    salary_distribution_stats(df, source_label)

Chart functions (return plotly Figure):
    chart_salary_distribution(df, source_label)
    chart_salary_by_experience(df, source_label)
    chart_salary_by_company_size(df, source_label)
    chart_salary_by_title(df, n, source_label)
    chart_salary_by_country(df, country_col, n, source_label)
    chart_salary_trend(ds, jid)
    chart_salary_by_work_setting(jid)
    chart_salary_by_remote_ratio(ds)
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _require(df: pd.DataFrame, col: str, fn: str) -> bool:
    if col not in df.columns:
        print(f"  [salary_analysis.{fn}] Warning: column '{col}' not found.")
        return False
    return True


def _agg_salary(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Group by group_col and return mean/median/count for salary_in_usd."""
    grp = (
        df.groupby(group_col)["salary_in_usd"]
          .agg(
              mean_usd=("mean"),
              median_usd=("median"),
              count=("count"),
          )
          .round(0)
          .reset_index()
    )
    grp = grp.rename(columns={group_col: "label"})
    return grp.sort_values("median_usd", ascending=False).reset_index(drop=True)


CHART_COLORS = px.colors.qualitative.Set2


# ---------------------------------------------------------------------------
# Data functions
# ---------------------------------------------------------------------------

def salary_overview(ds: pd.DataFrame, jid: pd.DataFrame) -> dict:
    """
    High-level salary KPIs for each dataset separately.
    Returns dict:
      {
        "ds_salaries":  {"mean", "median", "min", "max", "count"},
        "jobs_in_data": {"mean", "median", "min", "max", "count"},
      }
    """
    result = {}
    for label, df in [("ds_salaries", ds), ("jobs_in_data", jid)]:
        if "salary_in_usd" in df.columns and not df.empty:
            s = df["salary_in_usd"].dropna()
            result[label] = {
                "mean":   round(s.mean(), 0),
                "median": round(s.median(), 0),
                "min":    int(s.min()),
                "max":    int(s.max()),
                "count":  len(s),
            }
        else:
            result[label] = {}
    return result


def salary_by_job_title(
    df: pd.DataFrame,
    n: int = 15,
    source_label: str = "",
) -> pd.DataFrame:
    """
    Median salary per job title (top-n by record count).
    Returns DataFrame[label, mean_usd, median_usd, count].
    """
    for col in ("job_title", "salary_in_usd"):
        if not _require(df, col, "salary_by_job_title"):
            return pd.DataFrame()
    # Limit to top-n titles by frequency for a meaningful view
    top_titles = df["job_title"].value_counts().head(n).index.tolist()
    subset = df[df["job_title"].isin(top_titles)]
    return _agg_salary(subset, "job_title")


def salary_by_experience(
    df: pd.DataFrame,
    source_label: str = "",
) -> pd.DataFrame:
    """
    Salary by experience level.
    Returns DataFrame[label, mean_usd, median_usd, count].
    """
    for col in ("experience_level", "salary_in_usd"):
        if not _require(df, col, "salary_by_experience"):
            return pd.DataFrame()
    order = ["Entry-level", "Mid-level", "Senior", "Executive"]
    result = _agg_salary(df, "experience_level")
    result["_order"] = result["label"].apply(
        lambda x: order.index(x) if x in order else 99
    )
    return result.sort_values("_order").drop(columns="_order").reset_index(drop=True)


def salary_by_company_size(
    df: pd.DataFrame,
    source_label: str = "",
) -> pd.DataFrame:
    """
    Salary by company size (S / M / L).
    Returns DataFrame[label, mean_usd, median_usd, count].
    """
    for col in ("company_size", "salary_in_usd"):
        if not _require(df, col, "salary_by_company_size"):
            return pd.DataFrame()
    result = _agg_salary(df, "company_size")
    size_order = {"S": 0, "M": 1, "L": 2}
    result["_order"] = result["label"].map(size_order).fillna(99)
    return result.sort_values("_order").drop(columns="_order").reset_index(drop=True)


def salary_by_country(
    df: pd.DataFrame,
    country_col: str = "company_location",
    n: int = 15,
    source_label: str = "",
) -> pd.DataFrame:
    """
    Salary by country / location column.
    Returns DataFrame[label, mean_usd, median_usd, count] for top-n locations.
    """
    for col in (country_col, "salary_in_usd"):
        if not _require(df, col, "salary_by_country"):
            return pd.DataFrame()
    top_locs = df[country_col].value_counts().head(n).index.tolist()
    subset = df[df[country_col].isin(top_locs)]
    result = _agg_salary(subset, country_col)
    return result


def salary_by_work_setting(jid: pd.DataFrame) -> pd.DataFrame:
    """
    Salary by work_setting (Remote / Hybrid / In-person) from jobs_in_data.
    Returns DataFrame[label, mean_usd, median_usd, count].
    """
    for col in ("work_setting", "salary_in_usd"):
        if not _require(jid, col, "salary_by_work_setting"):
            return pd.DataFrame()
    return _agg_salary(jid, "work_setting")


def salary_by_remote_ratio(ds: pd.DataFrame) -> pd.DataFrame:
    """
    Salary by remote_ratio (0 / 50 / 100) from ds_salaries.
    Returns DataFrame[label, mean_usd, median_usd, count].
    """
    for col in ("remote_ratio", "salary_in_usd"):
        if not _require(ds, col, "salary_by_remote_ratio"):
            return pd.DataFrame()
    label_map = {0: "Onsite (0%)", 50: "Hybrid (50%)", 100: "Remote (100%)"}
    df = ds.copy()
    df["remote_label"] = df["remote_ratio"].map(label_map)
    return _agg_salary(df, "remote_label")


def yearly_salary_trend(
    df: pd.DataFrame,
    source_label: str = "",
) -> pd.DataFrame:
    """
    Year-wise median and mean salary for a single dataset.
    Returns DataFrame[work_year, median_usd, mean_usd].
    """
    for col in ("work_year", "salary_in_usd"):
        if not _require(df, col, "yearly_salary_trend"):
            return pd.DataFrame()
    grp = (
        df.groupby("work_year")["salary_in_usd"]
          .agg(median_usd="median", mean_usd="mean")
          .round(0)
          .reset_index()
    )
    return grp.sort_values("work_year").reset_index(drop=True)


def salary_distribution_stats(
    df: pd.DataFrame,
    source_label: str = "",
) -> pd.DataFrame:
    """
    Descriptive statistics for salary_in_usd (count, mean, std, min,
    25th, 50th, 75th percentile, max).
    Returns a one-row DataFrame.
    """
    if not _require(df, "salary_in_usd", "salary_distribution_stats"):
        return pd.DataFrame()
    desc = df["salary_in_usd"].describe().round(0).to_frame().T
    desc["source"] = source_label
    return desc.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Chart functions
# ---------------------------------------------------------------------------

def chart_salary_distribution(
    df: pd.DataFrame,
    source_label: str = "",
) -> go.Figure:
    """Histogram of salary_in_usd distribution."""
    if not _require(df, "salary_in_usd", "chart_salary_distribution"):
        return go.Figure()
    fig = px.histogram(
        df,
        x="salary_in_usd",
        nbins=50,
        title=f"Salary Distribution (USD){' — ' + source_label if source_label else ''}",
        labels={"salary_in_usd": "Annual Salary (USD)"},
        color_discrete_sequence=["#2563eb"],
    )
    fig.update_layout(bargap=0.05, yaxis_title="Number of Records")
    return fig


def chart_salary_by_experience(
    df: pd.DataFrame,
    source_label: str = "",
) -> go.Figure:
    """Bar chart: Median salary by experience level."""
    data = salary_by_experience(df, source_label)
    if data.empty:
        return go.Figure()
    fig = px.bar(
        data,
        x="label",
        y="median_usd",
        title=f"Median Salary by Experience Level{' — ' + source_label if source_label else ''}",
        labels={"median_usd": "Median Salary (USD)", "label": "Experience Level"},
        color="label",
        color_discrete_sequence=CHART_COLORS,
        text="median_usd",
    )
    fig.update_traces(texttemplate="$%{text:,.0f}", textposition="outside")
    fig.update_layout(showlegend=False, xaxis_title="")
    return fig


def chart_salary_by_company_size(
    df: pd.DataFrame,
    source_label: str = "",
) -> go.Figure:
    """Bar chart: Median salary by company size."""
    data = salary_by_company_size(df, source_label)
    if data.empty:
        return go.Figure()
    fig = px.bar(
        data,
        x="label",
        y="median_usd",
        title=f"Median Salary by Company Size{' — ' + source_label if source_label else ''}",
        labels={"median_usd": "Median Salary (USD)", "label": "Company Size"},
        color="label",
        color_discrete_sequence=CHART_COLORS,
        text="median_usd",
    )
    size_labels = {"S": "Small (S)", "M": "Medium (M)", "L": "Large (L)"}
    fig.update_traces(texttemplate="$%{text:,.0f}", textposition="outside")
    fig.update_layout(
        showlegend=False,
        xaxis=dict(ticktext=list(size_labels.values()), tickvals=list(size_labels.keys())),
        xaxis_title="",
    )
    return fig


def chart_salary_by_title(
    df: pd.DataFrame,
    n: int = 15,
    source_label: str = "",
) -> go.Figure:
    """Horizontal bar chart: Median salary by job title (top-n)."""
    data = salary_by_job_title(df, n, source_label)
    if data.empty:
        return go.Figure()
    data_sorted = data.sort_values("median_usd")
    fig = px.bar(
        data_sorted,
        x="median_usd",
        y="label",
        orientation="h",
        title=f"Median Salary by Job Title{' — ' + source_label if source_label else ''}",
        labels={"median_usd": "Median Salary (USD)", "label": "Job Title"},
        color="median_usd",
        color_continuous_scale="Blues",
        text="median_usd",
    )
    fig.update_traces(texttemplate="$%{text:,.0f}", textposition="outside")
    fig.update_layout(coloraxis_showscale=False, yaxis_title="", margin=dict(l=10, r=10))
    return fig


def chart_salary_by_country(
    df: pd.DataFrame,
    country_col: str = "company_location",
    n: int = 15,
    source_label: str = "",
) -> go.Figure:
    """Horizontal bar chart: Median salary by country / location."""
    data = salary_by_country(df, country_col, n, source_label)
    if data.empty:
        return go.Figure()
    data_sorted = data.sort_values("median_usd")
    fig = px.bar(
        data_sorted,
        x="median_usd",
        y="label",
        orientation="h",
        title=f"Median Salary by Country{' — ' + source_label if source_label else ''}",
        labels={"median_usd": "Median Salary (USD)", "label": "Country"},
        color="median_usd",
        color_continuous_scale="Greens",
        text="median_usd",
    )
    fig.update_traces(texttemplate="$%{text:,.0f}", textposition="outside")
    fig.update_layout(coloraxis_showscale=False, yaxis_title="", margin=dict(l=10, r=10))
    return fig


def chart_salary_trend(ds: pd.DataFrame, jid: pd.DataFrame) -> go.Figure:
    """
    Multi-line chart: Median salary trend (2020-2023) for both datasets.
    Explicitly labelled as separate sources.
    """
    fig = go.Figure()
    colors = {"ds_salaries": "#2563eb", "jobs_in_data": "#16a34a"}
    styles = {"ds_salaries": "solid", "jobs_in_data": "dash"}
    for label, df in [("ds_salaries", ds), ("jobs_in_data", jid)]:
        trend = yearly_salary_trend(df, label)
        if trend.empty:
            continue
        fig.add_trace(go.Scatter(
            x=trend["work_year"],
            y=trend["median_usd"],
            mode="lines+markers",
            name=f"{label} (median)",
            line=dict(color=colors[label], dash=styles[label], width=2),
            marker=dict(size=8),
        ))
        fig.add_trace(go.Scatter(
            x=trend["work_year"],
            y=trend["mean_usd"],
            mode="lines",
            name=f"{label} (mean)",
            line=dict(color=colors[label], dash="dot", width=1),
            opacity=0.6,
        ))
    fig.update_layout(
        title="Year-wise Salary Trend (USD) — ds_salaries vs jobs_in_data (independent sources)",
        xaxis_title="Year",
        yaxis_title="Salary (USD)",
        legend_title="Source / Metric",
    )
    return fig


def chart_salary_by_work_setting(jid: pd.DataFrame) -> go.Figure:
    """Bar chart: Median salary by work_setting (jobs_in_data)."""
    data = salary_by_work_setting(jid)
    if data.empty:
        return go.Figure()
    fig = px.bar(
        data,
        x="label",
        y="median_usd",
        title="Median Salary by Work Setting (jobs_in_data)",
        labels={"median_usd": "Median Salary (USD)", "label": "Work Setting"},
        color="label",
        color_discrete_sequence=CHART_COLORS,
        text="median_usd",
    )
    fig.update_traces(texttemplate="$%{text:,.0f}", textposition="outside")
    fig.update_layout(showlegend=False, xaxis_title="")
    return fig


def chart_salary_by_remote_ratio(ds: pd.DataFrame) -> go.Figure:
    """Bar chart: Median salary by remote ratio (ds_salaries)."""
    data = salary_by_remote_ratio(ds)
    if data.empty:
        return go.Figure()
    fig = px.bar(
        data,
        x="label",
        y="median_usd",
        title="Median Salary by Remote Ratio (ds_salaries)",
        labels={"median_usd": "Median Salary (USD)", "label": "Work Type"},
        color="label",
        color_discrete_sequence=CHART_COLORS,
        text="median_usd",
    )
    fig.update_traces(texttemplate="$%{text:,.0f}", textposition="outside")
    fig.update_layout(showlegend=False, xaxis_title="")
    return fig


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import os
    BASE = os.path.join(os.path.dirname(__file__), "..")
    ds  = pd.read_csv(os.path.join(BASE, "data/cleaned/ds_salaries_clean.csv"))
    jid = pd.read_csv(os.path.join(BASE, "data/cleaned/jobs_in_data_clean.csv"))

    print("=== salary_overview ===")
    ov = salary_overview(ds, jid)
    for src, stats in ov.items():
        print(f"  {src}: {stats}")

    print("\n=== salary_by_experience (ds_salaries) ===")
    print(salary_by_experience(ds, "ds_salaries").to_string(index=False))

    print("\n=== salary_by_experience (jobs_in_data) ===")
    print(salary_by_experience(jid, "jobs_in_data").to_string(index=False))

    print("\n=== salary_by_company_size (ds_salaries) ===")
    print(salary_by_company_size(ds, "ds_salaries").to_string(index=False))

    print("\n=== salary_by_company_size (jobs_in_data) ===")
    print(salary_by_company_size(jid, "jobs_in_data").to_string(index=False))

    print("\n=== salary_by_country top 10 (ds_salaries) ===")
    print(salary_by_country(ds, "company_location", 10, "ds_salaries").to_string(index=False))

    print("\n=== salary_by_work_setting (jobs_in_data) ===")
    print(salary_by_work_setting(jid).to_string(index=False))

    print("\n=== salary_by_remote_ratio (ds_salaries) ===")
    print(salary_by_remote_ratio(ds).to_string(index=False))

    print("\n=== yearly_salary_trend (ds_salaries) ===")
    print(yearly_salary_trend(ds, "ds_salaries").to_string(index=False))

    print("\n=== yearly_salary_trend (jobs_in_data) ===")
    print(yearly_salary_trend(jid, "jobs_in_data").to_string(index=False))

    print("\n=== salary_distribution_stats (ds_salaries) ===")
    print(salary_distribution_stats(ds, "ds_salaries").to_string(index=False))

    # Chart type checks
    import plotly.graph_objects as _go
    for fn_name, fig in [
        ("chart_salary_distribution (ds)",   chart_salary_distribution(ds, "ds_salaries")),
        ("chart_salary_by_experience (ds)",  chart_salary_by_experience(ds, "ds_salaries")),
        ("chart_salary_by_company_size (ds)",chart_salary_by_company_size(ds, "ds_salaries")),
        ("chart_salary_by_title (ds)",       chart_salary_by_title(ds, 10, "ds_salaries")),
        ("chart_salary_by_country (ds)",     chart_salary_by_country(ds, "company_location", 10, "ds_salaries")),
        ("chart_salary_trend",               chart_salary_trend(ds, jid)),
        ("chart_salary_by_work_setting",     chart_salary_by_work_setting(jid)),
        ("chart_salary_by_remote_ratio",     chart_salary_by_remote_ratio(ds)),
    ]:
        assert isinstance(fig, _go.Figure), f"{fn_name} did not return a Figure"
        print(f"  [OK] {fn_name}")

    # Empty data safety
    empty = pd.DataFrame()
    salary_overview(empty, empty)
    salary_by_experience(empty)
    chart_salary_distribution(empty)
    print("\n  [OK] Empty DataFrame handled without crash")
    print("\nsalary_analysis.py self-test PASSED.")
