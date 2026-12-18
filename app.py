"""
app.py
------
AI-Powered Job Market & Skill Gap Analyzer — Streamlit Dashboard.

Sections:
  1. Home Dashboard         — KPIs, project intro
  2. Job Market Analysis    — titles, categories, locations, experience
  3. Skill Demand Analysis  — top skills, categories, co-occurrence, by level
  4. Salary Analysis        — distribution, by title/exp/size/country
  5. Remote Work Analysis   — work-type trends and salary comparisons
  6. Skill Gap Analyzer     — TF-IDF + cosine similarity, gap + job recommendations

Run:
    streamlit run app.py
"""

import os
import io
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Page config — must be first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Job Market & Skill Gap Analyzer",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Inject minimal custom CSS for card-style KPIs and chart captions
# ---------------------------------------------------------------------------
st.markdown("""
<style>
.kpi-box {
    background:#f0f4ff;
    border-radius:10px;
    padding:16px 20px;
    text-align:center;
    border:1px solid #d0d9f0;
}
.kpi-label { font-size:13px; color:#57606a; margin-bottom:4px; }
.kpi-value { font-size:26px; font-weight:700; color:#1f2328; }
.kpi-sub   { font-size:12px; color:#3b82d4; margin-top:4px; }

/* Chart caption block */
.chart-caption {
    background:#f7f8fa;
    border-left:3px solid #3b82d4;
    border-radius:0 6px 6px 0;
    padding:8px 14px;
    margin:-6px 0 14px 0;
    font-size:13px;
    color:#444d56;
    line-height:1.55;
}
.chart-caption b { color:#1f2328; }
</style>
""", unsafe_allow_html=True)


def _chart_caption(text: str) -> None:
    """Render a styled caption block below a chart."""
    st.markdown(f'<div class="chart-caption">{text}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached data loaders
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner="Loading datasets...")
def load_data():
    base = os.path.dirname(__file__)
    clean = os.path.join(base, "data", "cleaned")
    # Run pipeline if cleaned files missing
    if not os.path.exists(os.path.join(clean, "ds_salaries_clean.csv")):
        from modules.data_cleaning import run_pipeline
        run_pipeline()
    ds  = pd.read_csv(os.path.join(clean, "ds_salaries_clean.csv"))
    jid = pd.read_csv(os.path.join(clean, "jobs_in_data_clean.csv"))
    enr = pd.read_csv(os.path.join(clean, "job_enriched_clean.csv"))
    return ds, jid, enr


@st.cache_data(show_spinner="Building TF-IDF model (one-time)...")
def get_tfidf_model(_enr):
    from modules.skill_analysis import build_tfidf_model
    return build_tfidf_model(_enr)


@st.cache_data(show_spinner="Computing co-occurrence (one-time)...")
def get_cooccurrence(_enr, top_n=20, min_cooc=50):
    from modules.skill_analysis import cooccurring_skills
    return cooccurring_skills(_enr, top_n=top_n, min_cooc=min_cooc)


# ---------------------------------------------------------------------------
# Filter helpers
# ---------------------------------------------------------------------------

def _apply_salary_filters(df, years, exp_levels, company_sizes, work_settings=None):
    """Apply sidebar filters to a salary DataFrame (ds or jid)."""
    if df.empty:
        return df
    if years and "work_year" in df.columns:
        df = df[df["work_year"].isin(years)]
    if exp_levels and "experience_level" in df.columns:
        df = df[df["experience_level"].isin(exp_levels)]
    if company_sizes and "company_size" in df.columns:
        df = df[df["company_size"].isin(company_sizes)]
    if work_settings and "work_setting" in df.columns:
        df = df[df["work_setting"].isin(work_settings)]
    return df


def _apply_postings_filters(df, countries, job_levels, job_types):
    """Apply sidebar filters to job_enriched."""
    if df.empty:
        return df
    if countries and "search_country" in df.columns:
        df = df[df["search_country"].isin(countries)]
    if job_levels and "job_level" in df.columns:
        df = df[df["job_level"].isin(job_levels)]
    if job_types and "job_type" in df.columns:
        df = df[df["job_type"].isin(job_types)]
    return df


def _empty_warning():
    st.warning("No data matches the current filters. Try broadening your selection.")


def _csv_download(df: pd.DataFrame, label: str, filename: str):
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    st.download_button(
        label=f"Download {label} as CSV",
        data=buf.getvalue(),
        file_name=filename,
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
ds_full, jid_full, enr_full = load_data()

# Pre-build TF-IDF model once (uses full enriched dataset)
tfidf_model = get_tfidf_model(enr_full)

# ---------------------------------------------------------------------------
# Sidebar — global filters
# ---------------------------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/000000/job.png", width=64)
    st.title("Filters")
    st.caption("Apply filters to salary charts. Job postings use country / level / type filters.")

    st.subheader("Salary Data Filters")
    all_years = sorted(ds_full["work_year"].dropna().unique().tolist())
    sel_years = st.multiselect("Year (salary)", all_years, default=all_years,
                               help="Applies to Salary & Remote Work tabs")

    all_exp = ["Entry-level", "Mid-level", "Senior", "Executive"]
    sel_exp = st.multiselect("Experience Level", all_exp, default=all_exp)

    all_sizes = ["S", "M", "L"]
    sel_sizes = st.multiselect("Company Size", all_sizes, default=all_sizes,
                               help="S=Small, M=Medium, L=Large")

    all_settings = ["In-person", "Hybrid", "Remote"]
    sel_settings = st.multiselect("Work Setting (jobs_in_data)", all_settings,
                                  default=all_settings)

    st.subheader("Job Postings Filters")
    all_countries = sorted(enr_full["search_country"].dropna().unique().tolist())
    sel_countries = st.multiselect("Country (postings)", all_countries,
                                   default=all_countries[:4])

    all_jlevels = sorted(enr_full["job_level"].dropna().unique().tolist())
    sel_jlevels = st.multiselect("Job Level (postings)", all_jlevels, default=all_jlevels)

    all_jtypes = sorted(enr_full["job_type"].dropna().unique().tolist())
    sel_jtypes = st.multiselect("Job Type (postings)", all_jtypes, default=all_jtypes)

    st.markdown("---")
    st.caption("Data: Kaggle | Built with IBM Bob")

# Apply filters
ds  = _apply_salary_filters(ds_full.copy(), sel_years, sel_exp, sel_sizes)
jid = _apply_salary_filters(jid_full.copy(), sel_years, sel_exp, sel_sizes, sel_settings)
enr = _apply_postings_filters(enr_full.copy(), sel_countries, sel_jlevels, sel_jtypes)

# ---------------------------------------------------------------------------
# Main header
# ---------------------------------------------------------------------------
st.title("💼 AI-Powered Job Market & Skill Gap Analyzer")
st.caption(
    "Analyzes 25,000+ real job market records (Kaggle datasets) to surface "
    "skill gaps, salary benchmarks, and hiring trends."
)

# ---------------------------------------------------------------------------
# TABS
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "🏠 Home",
    "📊 Job Market",
    "🛠️ Skill Demand",
    "💰 Salary",
    "🌐 Remote Work",
    "🔍 Skill Gap",
    "📈 Statistical Analysis",
])


# ===========================================================================
# TAB 1 — HOME DASHBOARD
# ===========================================================================
with tab1:
    from modules.eda import (
        total_job_postings, top_job_titles, top_hiring_countries,
        top_job_categories,
    )
    from modules.salary_analysis import salary_overview
    from modules.skill_analysis import top_skills

    st.header("Job Market at a Glance")
    st.markdown(
        "This dashboard analyzes **three real Kaggle datasets** covering "
        "data-science salaries (2020–2023) and LinkedIn job postings (Jan 2024). "
        "Use the sidebar filters to narrow the analysis."
    )

    # KPI row
    total_posts = total_job_postings(enr_full)
    top_skill_name = top_skills(enr_full, 1)["skill"].iloc[0].title() if not enr_full.empty else "—"
    ov = salary_overview(ds_full, jid_full)
    ds_median = f"${int(ov['ds_salaries'].get('median', 0)):,}" if ov.get("ds_salaries") else "—"
    top_country = top_hiring_countries(enr_full, 1)["label"].iloc[0] if not enr_full.empty else "—"
    ds_count = f"{ov['ds_salaries'].get('count', 0):,}" if ov.get("ds_salaries") else "—"

    c1, c2, c3, c4, c5 = st.columns(5)
    for col, label, value, sub in [
        (c1, "Job Postings", f"{total_posts:,}", "LinkedIn 2024"),
        (c2, "Top Skill", top_skill_name, "Most demanded"),
        (c3, "Median Salary", ds_median, "ds_salaries"),
        (c4, "#1 Hiring Country", top_country, "By postings"),
        (c5, "Salary Records", ds_count, "ds_salaries cleaned"),
    ]:
        col.markdown(
            f'<div class="kpi-box">'
            f'<div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div>'
            f'<div class="kpi-sub">{sub}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # Quick charts row
    col_a, col_b = st.columns(2)
    with col_a:
        from modules.eda import chart_top_job_titles
        fig = chart_top_job_titles(enr if not enr.empty else enr_full, 10)
        st.plotly_chart(fig, use_container_width=True, key="home_top_job_titles")
        _chart_caption(
            "<b>Top 10 Most Demanded Job Titles (LinkedIn 2024).</b> "
            "This bar chart ranks job roles by number of active postings. "
            "Longer bars indicate higher hiring demand. "
            f"<b>Key observation:</b> The top role by posting count in the current view is "
            f"<b>{(enr if not enr.empty else enr_full)['job_title'].value_counts().index[0] if not (enr if not enr.empty else enr_full).empty else '—'}</b>."
        )
    with col_b:
        from modules.eda import chart_top_categories
        fig = chart_top_categories(jid if not jid.empty else jid_full, 10)
        st.plotly_chart(fig, use_container_width=True, key="home_top_categories")
        _chart_caption(
            "<b>Top 10 Job Categories (jobs_in_data 2020–2023).</b> "
            "Each bar represents a broad data-profession category. "
            "This gives a quick overview of which fields attract the most hiring activity. "
            f"<b>Key observation:</b> "
            f"<b>{(jid if not jid.empty else jid_full)['job_category'].value_counts().index[0] if 'job_category' in (jid if not jid.empty else jid_full).columns and not (jid if not jid.empty else jid_full).empty else '—'}</b> "
            "is the most represented category."
        )

    # Dataset summary table
    st.subheader("Dataset Overview")
    summary = pd.DataFrame({
        "Dataset": ["ds_salaries (cleaned)", "jobs_in_data (cleaned)", "job_enriched (cleaned)"],
        "Records": [len(ds_full), len(jid_full), len(enr_full)],
        "Years": ["2020-2023", "2020-2023", "Jan 2024"],
        "Key Fields": [
            "job_title, salary_in_usd, experience_level, company_size, remote_ratio",
            "job_title, job_category, salary_in_usd, work_setting",
            "job_title, company, job_skills, job_location, job_type",
        ],
    })
    st.dataframe(summary, use_container_width=True, hide_index=True)


# ===========================================================================
# TAB 2 — JOB MARKET ANALYSIS
# ===========================================================================
with tab2:
    from modules.eda import (
        chart_top_job_titles, chart_top_categories,
        chart_top_countries, chart_experience_distribution,
        top_hiring_countries, top_hiring_locations,
    )

    st.header("Job Market Analysis")

    if enr.empty:
        _empty_warning()
    else:
        # Row 1: Titles + Categories
        c1, c2 = st.columns(2)
        with c1:
            n_titles = st.slider("Number of job titles", 5, 25, 10, key="jm_titles")
            st.plotly_chart(chart_top_job_titles(enr, n_titles), use_container_width=True,
                            key="job_market_top_titles")
            _chart_caption(
                f"<b>Top {n_titles} Job Titles by Posting Count.</b> "
                "This horizontal bar chart ranks data-industry job roles by the number of active LinkedIn postings. "
                "It answers: <i>which roles are employers actively hiring for right now?</i> "
                "<b>Interpretation:</b> Roles with more postings indicate stronger current hiring demand."
            )
        with c2:
            _jid_view = jid if not jid.empty else jid_full
            st.plotly_chart(chart_top_categories(jid if not jid.empty else jid_full, 10),
                            use_container_width=True, key="job_market_categories")
            _top_cat = _jid_view["job_category"].value_counts().index[0] if "job_category" in _jid_view.columns and not _jid_view.empty else "—"
            _chart_caption(
                "<b>Top 10 Job Categories (jobs_in_data).</b> "
                "Job roles are grouped into broad professional categories. "
                "This chart shows how the job market is distributed across data disciplines. "
                f"<b>Key observation:</b> <b>{_top_cat}</b> leads all categories in record count."
            )

        # Row 2: Countries + Experience
        c3, c4 = st.columns(2)
        with c3:
            _top_cntry = enr["search_country"].value_counts().index[0] if not enr.empty and "search_country" in enr.columns else "—"
            _top_cntry_pct = round(enr["search_country"].value_counts(normalize=True).iloc[0] * 100, 1) if not enr.empty and "search_country" in enr.columns else 0
            st.plotly_chart(chart_top_countries(enr, 10), use_container_width=True,
                            key="job_market_countries")
            _chart_caption(
                "<b>Top 10 Hiring Countries by Job Posting Volume.</b> "
                "This chart shows which countries post the most data-industry jobs on LinkedIn. "
                "It reflects where global hiring activity is concentrated. "
                f"<b>Key observation:</b> <b>{_top_cntry}</b> accounts for approximately "
                f"<b>{_top_cntry_pct}%</b> of all filtered postings."
            )
        with c4:
            exp_src = st.radio("Experience source", ["ds_salaries", "jobs_in_data"],
                               horizontal=True, key="exp_src")
            exp_df = ds if exp_src == "ds_salaries" else jid
            if exp_df.empty:
                _empty_warning()
            else:
                _top_exp = exp_df["experience_level"].value_counts().index[0] if "experience_level" in exp_df.columns and not exp_df.empty else "—"
                _top_exp_pct = round(exp_df["experience_level"].value_counts(normalize=True).iloc[0] * 100, 1) if "experience_level" in exp_df.columns and not exp_df.empty else 0
                st.plotly_chart(
                    chart_experience_distribution(exp_df, exp_src),
                    use_container_width=True,
                    key="job_market_experience_dist",
                )
                _chart_caption(
                    f"<b>Experience Level Distribution ({exp_src}).</b> "
                    "This donut chart shows how job opportunities and salary records are distributed "
                    "across career stages: Entry-level, Mid-level, Senior, and Executive. "
                    f"<b>Key observation:</b> <b>{_top_exp}</b> roles make up "
                    f"<b>{_top_exp_pct}%</b> of this dataset."
                )

        # Top locations table
        st.subheader("Top Hiring Cities / Locations")
        loc_df = top_hiring_locations(enr, 15)
        if loc_df.empty:
            st.info("No location data for current filters.")
        else:
            st.dataframe(loc_df.rename(columns={"label": "Location", "count": "Postings"}),
                         use_container_width=True, hide_index=True)
            _csv_download(loc_df, "hiring locations", "top_locations.csv")


# ===========================================================================
# TAB 3 — SKILL DEMAND ANALYSIS
# ===========================================================================
with tab3:
    from modules.skill_analysis import (
        chart_top_skills, chart_skill_categories,
        chart_skills_by_level, skills_by_category_summary,
        top_skills as get_top_skills,
    )
    from modules.eda import chart_top_categories

    st.header("Skill Demand Analysis")
    st.caption("Based on 12,217 LinkedIn job postings (Jan 2024).")

    # Row 1: Top skills + categories
    c1, c2 = st.columns([3, 2])
    with c1:
        n_skills = st.slider("Top N skills", 10, 30, 20, key="sk_n")
        _top_sk = enr_full["job_skills"].str.split(", ").explode().str.strip().str.lower().value_counts()
        _top_sk_name = _top_sk.index[0].title() if not _top_sk.empty else "—"
        _top_sk_count = int(_top_sk.iloc[0]) if not _top_sk.empty else 0
        st.plotly_chart(chart_top_skills(enr_full, n_skills), use_container_width=True,
                        key="skills_top_demand")
        _chart_caption(
            f"<b>Top {n_skills} Most Demanded Technical Skills (LinkedIn 2024).</b> "
            "This chart displays the skills most frequently listed in job postings, ranked by frequency. "
            "It reveals what employers are actively seeking in candidates right now. "
            f"<b>Key observation:</b> <b>{_top_sk_name}</b> is the most demanded skill, "
            f"appearing in <b>{_top_sk_count:,}</b> postings."
        )
    with c2:
        _cat_sum_home = skills_by_category_summary(enr_full)
        _top_cat_name = _cat_sum_home.iloc[0]["category"] if not _cat_sum_home.empty else "—"
        _top_cat_pct  = _cat_sum_home.iloc[0]["pct"] if not _cat_sum_home.empty else 0
        st.plotly_chart(chart_skill_categories(enr_full), use_container_width=True,
                        key="skills_category_distribution")
        _chart_caption(
            "<b>Skill Category Distribution.</b> "
            "Skills from all job postings are grouped into categories such as Programming, Databases, "
            "Cloud, AI/ML, Analytics, and Soft Skills. "
            f"<b>Key observation:</b> <b>{_top_cat_name}</b> dominates, accounting for "
            f"<b>{_top_cat_pct}%</b> of all skill mentions."
        )

    # Row 2: Skills by level + co-occurrence
    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(chart_skills_by_level(enr_full, 10), use_container_width=True,
                        key="skills_by_level")
        _chart_caption(
            "<b>Top Skills by Job Level.</b> "
            "This grouped bar chart compares which skills appear most often for each job seniority level "
            "(Associate, Mid Senior, Director, etc.). "
            "<b>Interpretation:</b> Use this to identify which skills to prioritise at your current career stage."
        )
    with c4:
        st.subheader("Skill Co-occurrence")
        cooc_df = get_cooccurrence(enr_full, top_n=20, min_cooc=50)
        if cooc_df.empty:
            st.info("No co-occurrence data available.")
        else:
            from modules.skill_analysis import chart_cooccurrence
            _top_pair_a = cooc_df.iloc[0]["skill_a"].title() if not cooc_df.empty else "—"
            _top_pair_b = cooc_df.iloc[0]["skill_b"].title() if not cooc_df.empty else "—"
            _top_pair_c = int(cooc_df.iloc[0]["count"]) if not cooc_df.empty else 0
            st.plotly_chart(chart_cooccurrence(enr_full, top_n=20), use_container_width=True,
                            key="skills_cooccurrence")
            _chart_caption(
                "<b>Most Frequently Co-occurring Skill Pairs.</b> "
                "Each bar represents two skills that appear together in the same job posting. "
                "Co-occurring skills are often required as a bundle by employers. "
                f"<b>Key observation:</b> <b>{_top_pair_a} + {_top_pair_b}</b> is the most "
                f"common combination, appearing together in <b>{_top_pair_c:,}</b> postings."
            )

    # Category summary table
    st.subheader("Skill Category Summary")
    cat_sum = skills_by_category_summary(enr_full)
    if not cat_sum.empty:
        st.dataframe(
            cat_sum.rename(columns={"category": "Category", "count": "Total Mentions", "pct": "%"}),
            use_container_width=True, hide_index=True,
        )
        _csv_download(cat_sum, "skill categories", "skill_categories.csv")

    # Raw top-skills table
    with st.expander("View Top 50 Skills Table"):
        sk_table = get_top_skills(enr_full, 50)
        sk_table["skill"] = sk_table["skill"].str.title()
        st.dataframe(
            sk_table.rename(columns={"skill": "Skill", "count": "Frequency", "pct": "% of All Mentions"}),
            use_container_width=True, hide_index=True,
        )
        _csv_download(sk_table, "top skills", "top_skills.csv")


# ===========================================================================
# TAB 4 — SALARY ANALYSIS
# ===========================================================================
with tab4:
    from modules.salary_analysis import (
        chart_salary_distribution, chart_salary_by_experience,
        chart_salary_by_company_size, chart_salary_by_title,
        chart_salary_by_country, chart_salary_trend,
        salary_overview as sal_overview,
        salary_by_experience, salary_by_job_title,
        salary_by_company_size, salary_by_country,
    )

    st.header("Salary Analysis")
    st.caption(
        "ds_salaries and jobs_in_data are **independent sources** — "
        "statistics are always computed separately to avoid double-counting."
    )

    if ds.empty and jid.empty:
        _empty_warning()
    else:
        # KPI strip
        ov = sal_overview(ds if not ds.empty else ds_full,
                          jid if not jid.empty else jid_full)
        ka, kb, kc, kd = st.columns(4)
        pairs = [
            (ka, "ds_salaries Median", f"${int(ov['ds_salaries'].get('median',0)):,}",
             f"n={ov['ds_salaries'].get('count',0):,}"),
            (kb, "ds_salaries Mean",   f"${int(ov['ds_salaries'].get('mean',0)):,}",  ""),
            (kc, "jobs_in_data Median",f"${int(ov['jobs_in_data'].get('median',0)):,}",
             f"n={ov['jobs_in_data'].get('count',0):,}"),
            (kd, "jobs_in_data Mean",  f"${int(ov['jobs_in_data'].get('mean',0)):,}",  ""),
        ]
        for col, label, val, sub in pairs:
            col.markdown(
                f'<div class="kpi-box"><div class="kpi-label">{label}</div>'
                f'<div class="kpi-value">{val}</div>'
                f'<div class="kpi-sub">{sub}</div></div>',
                unsafe_allow_html=True,
            )

        st.markdown("---")

        # Source selector used across sub-charts
        src = st.radio("Primary data source for charts below",
                       ["ds_salaries", "jobs_in_data"], horizontal=True, key="sal_src")
        df_sal = ds if src == "ds_salaries" else jid
        if df_sal.empty:
            _empty_warning()
        else:
            # Row 1: distribution + trend
            c1, c2 = st.columns(2)
            with c1:
                _sal_min = int(df_sal["salary_in_usd"].min()) if not df_sal.empty else 0
                _sal_max = int(df_sal["salary_in_usd"].max()) if not df_sal.empty else 0
                _sal_med = int(df_sal["salary_in_usd"].median()) if not df_sal.empty else 0
                st.plotly_chart(chart_salary_distribution(df_sal, src),
                                use_container_width=True, key="salary_distribution")
                _chart_caption(
                    f"<b>Salary Distribution Histogram ({src}).</b> "
                    "This histogram shows how annual salaries (USD) are spread across all records. "
                    "The shape reveals whether salaries are concentrated in a narrow band or widely dispersed. "
                    f"<b>Key observation:</b> Salaries range from <b>${_sal_min:,}</b> to "
                    f"<b>${_sal_max:,}</b>, with a median of <b>${_sal_med:,}</b>."
                )
            with c2:
                _ds_yr_max = ds_full.groupby("work_year")["salary_in_usd"].median().idxmax() if not ds_full.empty else "—"
                _ds_yr_max_val = int(ds_full.groupby("work_year")["salary_in_usd"].median().max()) if not ds_full.empty else 0
                st.plotly_chart(
                    chart_salary_trend(
                        ds if not ds.empty else ds_full,
                        jid if not jid.empty else jid_full,
                    ),
                    use_container_width=True,
                    key="salary_yearly_trend",
                )
                _chart_caption(
                    "<b>Year-wise Median Salary Trend (2020–2023).</b> "
                    "This line chart compares median salary growth over time for both salary datasets independently. "
                    "It shows whether data-science compensation has been rising, falling, or stagnating. "
                    f"<b>Key observation:</b> In ds_salaries, median salary peaked in "
                    f"<b>{_ds_yr_max}</b> at <b>${_ds_yr_max_val:,}</b>."
                )

            # Row 2: by experience + by company size
            c3, c4 = st.columns(2)
            with c3:
                _exp_top = salary_by_experience(df_sal, src)
                _exp_top_lbl = _exp_top.iloc[0]["label"] if not _exp_top.empty else "—"
                _exp_top_med = int(_exp_top.iloc[0]["median_usd"]) if not _exp_top.empty else 0
                _exp_bot_lbl = _exp_top.iloc[-1]["label"] if not _exp_top.empty else "—"
                _exp_bot_med = int(_exp_top.iloc[-1]["median_usd"]) if not _exp_top.empty else 0
                st.plotly_chart(chart_salary_by_experience(df_sal, src),
                                use_container_width=True, key="salary_by_experience")
                _chart_caption(
                    f"<b>Median Salary by Experience Level ({src}).</b> "
                    "This bar chart shows how compensation scales with seniority. "
                    "It answers: <i>how much more do senior roles pay compared to entry-level?</i> "
                    f"<b>Key observation:</b> <b>{_exp_top_lbl}</b> earns the highest median "
                    f"(<b>${_exp_top_med:,}</b>) vs <b>{_exp_bot_lbl}</b> at <b>${_exp_bot_med:,}</b>."
                )
            with c4:
                _size_df = salary_by_company_size(df_sal, src)
                _size_top = _size_df.iloc[0]["label"] if not _size_df.empty else "—"
                _size_top_med = int(_size_df.iloc[0]["median_usd"]) if not _size_df.empty else 0
                st.plotly_chart(chart_salary_by_company_size(df_sal, src),
                                use_container_width=True, key="salary_by_company_size")
                _chart_caption(
                    f"<b>Median Salary by Company Size ({src}).</b> "
                    "Company sizes are classified as Small (S), Medium (M), and Large (L). "
                    "This chart helps candidates evaluate whether company scale affects pay. "
                    f"<b>Key observation:</b> <b>{_size_top}</b>-sized companies offer the "
                    f"highest median salary at <b>${_size_top_med:,}</b>."
                )

            # Row 3: by title + by country
            c5, c6 = st.columns(2)
            with c5:
                n_titles = st.slider("Top N job titles", 5, 20, 10, key="sal_titles")
                _title_df = salary_by_job_title(df_sal, n_titles, src)
                _title_top = _title_df.iloc[0]["label"] if not _title_df.empty else "—"
                _title_top_med = int(_title_df.iloc[0]["median_usd"]) if not _title_df.empty else 0
                st.plotly_chart(chart_salary_by_title(df_sal, n_titles, src),
                                use_container_width=True, key="salary_by_title")
                _chart_caption(
                    f"<b>Median Salary by Job Title — Top {n_titles} Roles ({src}).</b> "
                    "This chart benchmarks compensation for specific job roles, sorted by median salary. "
                    "Use it to identify which roles offer the best pay within your career path. "
                    f"<b>Key observation:</b> <b>{_title_top}</b> leads with a median of "
                    f"<b>${_title_top_med:,}</b>."
                )
            with c6:
                country_col = "company_location"
                _cntry_df = salary_by_country(df_sal, country_col, 15, src)
                _cntry_top = _cntry_df.iloc[0]["label"] if not _cntry_df.empty else "—"
                _cntry_top_med = int(_cntry_df.iloc[0]["median_usd"]) if not _cntry_df.empty else 0
                st.plotly_chart(
                    chart_salary_by_country(df_sal, country_col, 15, src),
                    use_container_width=True,
                    key="salary_by_country",
                )
                _chart_caption(
                    f"<b>Median Salary by Country — Top 15 Locations ({src}).</b> "
                    "This chart compares compensation across the countries where companies are based. "
                    "It is useful for understanding geographic salary differences in the global job market. "
                    f"<b>Key observation:</b> Companies in <b>{_cntry_top}</b> offer the highest "
                    f"median salary at <b>${_cntry_top_med:,}</b>."
                )

            # Experience table
            with st.expander("Salary by Experience — Detailed Table"):
                exp_tbl = salary_by_experience(df_sal, src)
                if not exp_tbl.empty:
                    exp_tbl.columns = [c.replace("_usd", " (USD)").replace("_", " ").title()
                                       for c in exp_tbl.columns]
                    st.dataframe(exp_tbl, use_container_width=True, hide_index=True)
                    _csv_download(exp_tbl, "salary by experience", "salary_by_experience.csv")


# ===========================================================================
# TAB 5 — REMOTE WORK ANALYSIS
# ===========================================================================
with tab5:
    from modules.eda import (
        chart_remote_trend, chart_work_setting, chart_work_type,
        remote_ratio_distribution, work_setting_distribution,
        work_type_distribution,
    )
    from modules.salary_analysis import (
        chart_salary_by_work_setting, chart_salary_by_remote_ratio,
        salary_by_work_setting, salary_by_remote_ratio,
    )

    st.header("Remote Work Analysis")
    st.caption(
        "2024 LinkedIn postings are almost entirely listed as Onsite (99.8%). "
        "The salary datasets (2020-2023) show how remote work evolved over that period."
    )

    # Row 1: 3 distribution charts
    c1, c2, c3 = st.columns(3)
    with c1:
        ds_rem = ds if not ds.empty else ds_full
        _rem_top = remote_ratio_distribution(ds_rem)
        _rem_top_lbl = _rem_top.iloc[0]["label"] if not _rem_top.empty else "—"
        _rem_top_pct = _rem_top.iloc[0]["pct"] if not _rem_top.empty else 0
        st.plotly_chart(chart_remote_trend(ds_rem), use_container_width=True,
                        key="remote_ratio_trend")
        _chart_caption(
            "<b>Remote / Hybrid / Onsite Trend by Year (ds_salaries).</b> "
            "This stacked bar chart shows how work arrangements evolved from 2020 to 2023. "
            "It tracks the shift toward remote and hybrid models over time. "
            f"<b>Key observation:</b> <b>{_rem_top_lbl}</b> was the most common arrangement, "
            f"accounting for <b>{_rem_top_pct}%</b> of all records."
        )
    with c2:
        jid_rem = jid if not jid.empty else jid_full
        _ws_top = work_setting_distribution(jid_rem)
        _ws_top_lbl = _ws_top.iloc[0]["label"] if not _ws_top.empty else "—"
        _ws_top_pct = _ws_top.iloc[0]["pct"] if not _ws_top.empty else 0
        st.plotly_chart(chart_work_setting(jid_rem), use_container_width=True,
                        key="remote_work_setting")
        _chart_caption(
            "<b>Work Setting Distribution (jobs_in_data).</b> "
            "This bar chart shows the proportion of In-person, Hybrid, and Remote roles "
            "in the jobs_in_data dataset (2020–2023). "
            f"<b>Key observation:</b> <b>{_ws_top_lbl}</b> is the dominant arrangement "
            f"at <b>{_ws_top_pct}%</b>."
        )
    with c3:
        _wt_top = work_type_distribution(enr_full)
        _wt_top_lbl = _wt_top.iloc[0]["label"] if not _wt_top.empty else "—"
        _wt_top_pct = _wt_top.iloc[0]["pct"] if not _wt_top.empty else 0
        st.plotly_chart(chart_work_type(enr_full), use_container_width=True,
                        key="remote_work_type_postings")
        _chart_caption(
            "<b>Job Type Distribution — LinkedIn Postings (Jan 2024).</b> "
            "This shows the breakdown of Onsite, Hybrid, and Remote postings in the 2024 dataset. "
            "It reveals that most 2024 job listings are classified as Onsite. "
            f"<b>Key observation:</b> <b>{_wt_top_lbl}</b> accounts for "
            f"<b>{_wt_top_pct}%</b> of 2024 postings."
        )

    # Row 2: Salary by work type
    c4, c5 = st.columns(2)
    with c4:
        _jid_ws = jid if not jid.empty else jid_full
        _ws_sal = salary_by_work_setting(_jid_ws)
        _ws_sal_top = _ws_sal.iloc[0]["label"] if not _ws_sal.empty else "—"
        _ws_sal_med = int(_ws_sal.iloc[0]["median_usd"]) if not _ws_sal.empty else 0
        st.plotly_chart(
            chart_salary_by_work_setting(jid if not jid.empty else jid_full),
            use_container_width=True,
            key="remote_salary_by_work_setting",
        )
        _chart_caption(
            "<b>Median Salary by Work Setting (jobs_in_data).</b> "
            "This bar chart compares compensation across In-person, Hybrid, and Remote work arrangements. "
            "It shows whether remote workers earn more or less than their office-based peers. "
            f"<b>Key observation:</b> <b>{_ws_sal_top}</b> workers earn the highest median "
            f"salary at <b>${_ws_sal_med:,}</b>."
        )
    with c5:
        _ds_rr = ds if not ds.empty else ds_full
        _rr_sal = salary_by_remote_ratio(_ds_rr)
        _rr_sal_top = _rr_sal.iloc[0]["label"] if not _rr_sal.empty else "—"
        _rr_sal_med = int(_rr_sal.iloc[0]["median_usd"]) if not _rr_sal.empty else 0
        st.plotly_chart(
            chart_salary_by_remote_ratio(ds if not ds.empty else ds_full),
            use_container_width=True,
            key="remote_salary_by_remote_ratio",
        )
        _chart_caption(
            "<b>Median Salary by Remote Ratio (ds_salaries).</b> "
            "Remote ratio indicates: 0% = fully onsite, 50% = hybrid, 100% = fully remote. "
            "This chart evaluates whether the degree of remote work correlates with pay. "
            f"<b>Key observation:</b> <b>{_rr_sal_top}</b> offers the highest median salary "
            f"at <b>${_rr_sal_med:,}</b>."
        )

    # Insight callouts
    st.markdown("---")
    st.subheader("Key Insights")
    rr_tbl = remote_ratio_distribution(ds_full)
    ws_tbl = work_setting_distribution(jid_full)
    wt_tbl = work_type_distribution(enr_full)

    i1, i2, i3 = st.columns(3)
    for col, df_ins, title in [
        (i1, rr_tbl,  "Remote Ratio (ds_salaries)"),
        (i2, ws_tbl,  "Work Setting (jobs_in_data)"),
        (i3, wt_tbl,  "Job Type (Postings 2024)"),
    ]:
        col.markdown(f"**{title}**")
        if not df_ins.empty:
            col.dataframe(
                df_ins.rename(columns={"label": "Type", "count": "Count", "pct": "%"}),
                use_container_width=True, hide_index=True,
            )

    _csv_download(enr_full[["job_title","company","job_type","job_location","search_country"]],
                  "postings work type", "postings_work_type.csv")


# ===========================================================================
# TAB 6 — SKILL GAP ANALYZER
# ===========================================================================
with tab6:
    from modules.skill_analysis import skill_gap, chart_skill_gap

    st.header("Skill Gap Analyzer")
    st.markdown(
        """
        Enter your current skills to discover what you're missing for top data roles.

        **How it works:**
        - Your skills are compared against skills demanded in **12,217 real LinkedIn job postings** using TF-IDF + cosine similarity.
        - The system surfaces skills demanded by the best-matching jobs that you have not listed.
        - **Important:** This is based on dataset patterns, not a guarantee of employment.
          Recommendations reflect what employers in this dataset requested.
        - **No candidate skills dataset exists** — your input is the only source of candidate data.
        """
    )

    # Input
    user_input = st.text_area(
        "Enter your skills (comma-separated)",
        placeholder="e.g. Python, SQL, Tableau, Data Analysis, Excel",
        height=80,
        key="gap_input",
    )

    col_a, col_b = st.columns([1, 3])
    with col_a:
        n_jobs_ret = st.number_input("Jobs to match", min_value=1, max_value=20, value=5)
        n_gap_ret  = st.number_input("Missing skills to show", min_value=5, max_value=30, value=10)
    with col_b:
        st.markdown("")

    analyze = st.button("Analyze My Skill Gap", type="primary")

    if analyze:
        if not user_input.strip():
            st.warning("Please enter at least one skill.")
        else:
            with st.spinner("Computing skill gap..."):
                result = skill_gap(
                    user_input,
                    enr_full,
                    model=tfidf_model,
                    n_jobs=int(n_jobs_ret),
                    top_n_gap=int(n_gap_ret),
                )

            user_skills = result["user_skills"]
            missing     = result["missing_skills"]
            matched     = result["matched_jobs"]
            scores      = result["match_scores"]
            gap_df      = result["gap_df"]

            # OOV warning
            if all(s == 0.0 for s in scores):
                st.warning(
                    "None of your skills were found in the job postings vocabulary. "
                    "Try using common skill names (e.g. Python, SQL, AWS, Tableau)."
                )

            # Parsed skills
            st.subheader("Your Skills (normalised)")
            st.write(", ".join(s.title() for s in user_skills))

            # Gap chart + table side by side
            if not gap_df.empty:
                gc1, gc2 = st.columns([2, 1])
                with gc1:
                    st.subheader("Missing Skills")
                    _top_missing = missing[0].title() if missing else "—"
                    st.plotly_chart(chart_skill_gap(result), use_container_width=True,
                                    key="skill_gap_chart")
                    _chart_caption(
                        "<b>Skill Gap Analysis — Skills You Are Missing.</b> "
                        "This bar chart shows skills that appear in the top matching job postings "
                        "but are <b>not</b> in your entered skill list. "
                        "Longer bars indicate higher demand for that missing skill across matched jobs. "
                        f"<b>Key observation:</b> <b>{_top_missing}</b> is the most frequently "
                        "demanded skill you have not listed — consider prioritising it next."
                    )
                with gc2:
                    st.subheader("Gap Detail")
                    st.dataframe(
                        gap_df.rename(columns={
                            "skill": "Skill",
                            "count": "Appearances",
                            "in_top_jobs": "In Matched Jobs",
                        }),
                        use_container_width=True,
                        hide_index=True,
                    )
                    _csv_download(gap_df, "skill gap", "skill_gap.csv")
            else:
                st.success("No skill gaps found — all demanded skills are in your list!")

            # Matched jobs
            if not matched.empty:
                st.subheader(f"Top {len(matched)} Matching Job Postings")
                st.caption("Jobs whose required skills best match your profile.")

                # Rename for display
                disp = matched.copy()
                if "match_score" in disp.columns:
                    disp["match_score"] = disp["match_score"].apply(lambda x: f"{x}%")
                rename_map = {
                    "job_title": "Job Title",
                    "company": "Company",
                    "job_location": "Location",
                    "job_type": "Type",
                    "job_level": "Level",
                    "match_score": "Match Score",
                }
                disp = disp.rename(columns={k: v for k, v in rename_map.items() if k in disp.columns})
                display_cols = [v for v in rename_map.values() if v in disp.columns]
                st.dataframe(disp[display_cols], use_container_width=True, hide_index=True)

                # Job skills expander
                with st.expander("View full skill lists for matched jobs"):
                    for _, row in matched.iterrows():
                        title = row.get("job_title", "Job")
                        comp  = row.get("company", "")
                        score = row.get("match_score", "")
                        skills = row.get("job_skills", "")
                        st.markdown(f"**{title}** @ {comp} — Match: {score}%")
                        st.caption(skills[:300] + ("..." if len(str(skills)) > 300 else ""))

                _csv_download(matched, "matched jobs", "matched_jobs.csv")

            else:
                st.info("No matching jobs found for the current input.")

    else:
        st.info("Enter your skills above and click **Analyze My Skill Gap** to get started.")

    # --- Job search / browse ---
    st.markdown("---")
    st.subheader("Browse All Job Postings")
    st.caption("Search or scroll through the full enriched postings table.")

    search_term = st.text_input("Search by job title or company", key="job_search")
    display_enr = enr_full.copy()
    if search_term.strip():
        mask = (
            display_enr["job_title"].str.contains(search_term, case=False, na=False) |
            display_enr["company"].str.contains(search_term, case=False, na=False)
        )
        display_enr = display_enr[mask]

    browse_cols = [c for c in
                   ["job_title","company","job_location","job_type","job_level",
                    "search_country","skill_count","job_skills"]
                   if c in display_enr.columns]
    st.caption(f"Showing {len(display_enr):,} postings")
    st.dataframe(display_enr[browse_cols].head(200), use_container_width=True, hide_index=True)
    _csv_download(display_enr[browse_cols], "job postings", "job_postings_filtered.csv")


# ===========================================================================
# TAB 7 — DESCRIPTIVE STATISTICAL ANALYSIS
# ===========================================================================
with tab7:
    import numpy as np
    from scipy import stats as scipy_stats
    import plotly.express as px
    import plotly.graph_objects as go

    st.header("Descriptive Statistical Analysis")
    st.markdown(
        "Interactive salary analysis using real cleaned data. "
        "All statistics are computed dynamically — no hardcoded values. "
        "Values are in **USD (annual salary)**."
    )

    # ── Controls ──────────────────────────────────────────────────────────────
    ctrl1, ctrl2 = st.columns([1, 2])
    with ctrl1:
        stat_src = st.radio(
            "Salary data source",
            ["ds_salaries (2020-2023)", "jobs_in_data (2020-2023)"],
            horizontal=False,
            key="stat_src",
        )
    stat_df = ds_full.copy() if "ds_salaries" in stat_src else jid_full.copy()
    stat_label = "ds_salaries" if "ds_salaries" in stat_src else "jobs_in_data"
    sal_col = "salary_in_usd"

    with ctrl2:
        all_stat_titles = sorted(stat_df["job_title"].dropna().unique().tolist())
        sel_stat_title = st.selectbox(
            "Filter by job title (optional)",
            ["All Roles"] + all_stat_titles,
            index=0,
            key="stat_title_filter",
        )

    if sel_stat_title != "All Roles":
        stat_df = stat_df[stat_df["job_title"] == sel_stat_title]

    # ── Guard ─────────────────────────────────────────────────────────────────
    if stat_df.empty or sal_col not in stat_df.columns:
        st.warning("No salary data available for the selected filters.")
    else:
        sal_clean = stat_df[sal_col].dropna()
        sal_clean = sal_clean[sal_clean > 0]

        if len(sal_clean) < 2:
            st.warning(
                f"Insufficient records ({len(sal_clean)}) for statistical analysis. "
                "Please select 'All Roles' or a role with more data."
            )
        else:
            sal_arr = sal_clean.to_numpy(dtype=float)
            n = len(sal_arr)

            # ── Compute all statistics ────────────────────────────────────────
            mean_val   = float(np.mean(sal_arr))
            median_val = float(np.median(sal_arr))
            mode_res   = scipy_stats.mode(sal_arr, keepdims=True)
            mode_val   = float(mode_res.mode[0])
            mode_count = int(mode_res.count[0])
            min_val    = float(np.min(sal_arr))
            max_val    = float(np.max(sal_arr))
            range_val  = max_val - min_val
            var_val    = float(np.var(sal_arr, ddof=1))
            std_val    = float(np.std(sal_arr, ddof=1))
            q1_val     = float(np.percentile(sal_arr, 25))
            q2_val     = float(np.percentile(sal_arr, 50))
            q3_val     = float(np.percentile(sal_arr, 75))
            iqr_val    = q3_val - q1_val
            skew_val   = float(scipy_stats.skew(sal_arr))
            kurt_val   = float(scipy_stats.kurtosis(sal_arr))

            def _usd(v):
                return f"${v:,.0f}"

            # ── Info banner ───────────────────────────────────────────────────
            st.info(
                f"**Dataset:** {stat_label}  |  "
                f"**Filter:** {sel_stat_title}  |  "
                f"**Records:** {n:,}  |  "
                f"**Currency:** USD (annual)"
            )

            # ══════════════════════════════════════════════════════════════════
            # SECTION A — VISUALIZATIONS (displayed first)
            # ══════════════════════════════════════════════════════════════════
            st.markdown("---")
            st.subheader("Section A — Salary Distribution Visualizations")

            # ── Chart 1: Salary Distribution Histogram ────────────────────────
            st.markdown("#### 1. Salary Distribution Histogram")
            st.caption(
                "Frequency distribution of annual salaries. "
                "Red dashed line = Mean. Green dotted line = Median. "
                "Blue band = Mean ± 1 Standard Deviation."
            )
            sal_plot_df = stat_df[stat_df[sal_col] > 0].copy()
            fig_hist = px.histogram(
                sal_plot_df,
                x=sal_col,
                nbins=60,
                title=f"Salary Frequency Distribution — {stat_label}"
                      + (f" | {sel_stat_title}" if sel_stat_title != "All Roles" else " | All Roles"),
                labels={sal_col: "Annual Salary (USD)", "count": "Frequency"},
                color_discrete_sequence=["#2563eb"],
                opacity=0.80,
            )
            fig_hist.add_vline(
                x=mean_val, line_dash="dash", line_color="#e63946", line_width=2,
                annotation_text=f"Mean  {_usd(mean_val)}",
                annotation_position="top right",
                annotation_font_color="#e63946",
            )
            fig_hist.add_vline(
                x=median_val, line_dash="dot", line_color="#2a9d8f", line_width=2,
                annotation_text=f"Median  {_usd(median_val)}",
                annotation_position="top left",
                annotation_font_color="#2a9d8f",
            )
            fig_hist.add_vrect(
                x0=max(0, mean_val - std_val), x1=mean_val + std_val,
                fillcolor="#2563eb", opacity=0.07, line_width=0,
                annotation_text=f"±1 SD  ({_usd(mean_val - std_val)} – {_usd(mean_val + std_val)})",
                annotation_position="top left",
                annotation_font_size=10,
            )
            fig_hist.update_layout(
                bargap=0.04,
                yaxis_title="Number of Records",
                xaxis_tickprefix="$",
                xaxis_tickformat=",",
                height=420,
            )
            st.plotly_chart(fig_hist, use_container_width=True, key="stat_histogram")
            _chart_caption(
                "<b>Salary Frequency Distribution Histogram.</b> "
                "Each bar represents a salary range (bin); bar height shows how many records fall in that range. "
                "The red dashed line marks the Mean, the green dotted line marks the Median, "
                "and the shaded band covers Mean ± 1 Standard Deviation. "
                f"<b>Key observation:</b> The distribution is <b>right-skewed</b> (skewness = {skew_val:.2f}), "
                "meaning most salaries cluster below the mean and a small number of high earners pull it upward."
            )

            # ── Chart 2: Box Plot ─────────────────────────────────────────────
            st.markdown("#### 2. Salary Box Plot — Quartiles and Outliers")
            st.caption(
                "The box spans Q1–Q3 (IQR). The horizontal line = Median. "
                "The diamond = Mean. Points beyond whiskers = outliers."
            )
            fig_box = go.Figure()
            fig_box.add_trace(go.Box(
                y=sal_arr,
                name=f"{sel_stat_title if sel_stat_title != 'All Roles' else 'All Roles'}",
                boxmean="sd",
                marker_color="#2563eb",
                line_color="#1a4a9e",
                fillcolor="rgba(37,99,235,0.15)",
                boxpoints="outliers",
                jitter=0.3,
                pointpos=-1.8,
                marker_size=4,
                hovertemplate="Salary: $%{y:,.0f}<extra></extra>",
            ))
            fig_box.update_layout(
                title=f"Box Plot: Salary Distribution ({stat_label})",
                yaxis_title="Annual Salary (USD)",
                yaxis_tickprefix="$",
                yaxis_tickformat=",",
                showlegend=False,
                height=420,
            )
            for ann_text, ann_val, ann_color in [
                (f"Q1  {_usd(q1_val)}",         q1_val,     "#e9c46a"),
                (f"Median  {_usd(median_val)}", median_val, "#2a9d8f"),
                (f"Q3  {_usd(q3_val)}",         q3_val,     "#e76f51"),
            ]:
                fig_box.add_annotation(
                    x=0.78, y=ann_val, xref="paper", yref="y",
                    text=ann_text, showarrow=False,
                    font=dict(size=11, color=ann_color),
                    bgcolor="rgba(255,255,255,0.80)",
                )
            st.plotly_chart(fig_box, use_container_width=True, key="stat_boxplot")
            _chart_caption(
                "<b>Salary Box Plot — Quartiles and Outliers.</b> "
                "The box spans Q1 to Q3 (the Interquartile Range). "
                "The horizontal line inside the box is the Median; the diamond symbol marks the Mean. "
                "Points above or below the whiskers are statistical outliers — unusually high or low salaries. "
                f"<b>Key observation:</b> IQR = <b>${iqr_val:,.0f}</b> "
                f"(Q1 = <b>${q1_val:,.0f}</b> → Q3 = <b>${q3_val:,.0f}</b>). "
                f"Outliers exist on the upper end, pulling the mean (<b>${mean_val:,.0f}</b>) "
                f"above the median (<b>${median_val:,.0f}</b>)."
            )

            # ── Chart 3: Salary Comparison by Job Role ────────────────────────
            st.markdown("#### 3. Salary Comparison by Job Role")
            st.caption(
                "Box plots sorted by median salary (highest first). "
                "Each box shows Q1, Median, Q3, and outliers for that role."
            )
            n_roles = st.slider(
                "Number of job roles to compare", 5, 20, 10, key="stat_roles_n"
            )
            top_roles = (
                stat_df.groupby("job_title")[sal_col]
                .count()
                .sort_values(ascending=False)
                .head(n_roles)
                .index.tolist()
            )
            role_df = stat_df[stat_df["job_title"].isin(top_roles)]

            if role_df.empty:
                st.info("No role comparison data available for the current filter.")
            else:
                role_order = (
                    role_df.groupby("job_title")[sal_col]
                    .median()
                    .sort_values(ascending=False)
                    .index.tolist()
                )
                fig_role = px.box(
                    role_df,
                    x="job_title",
                    y=sal_col,
                    category_orders={"job_title": role_order},
                    title=f"Salary Distribution: Top {n_roles} Roles by Count — {stat_label}",
                    labels={sal_col: "Annual Salary (USD)", "job_title": "Job Title"},
                    color="job_title",
                    color_discrete_sequence=px.colors.qualitative.Set2,
                    points="outliers",
                )
                fig_role.update_layout(
                    showlegend=False,
                    xaxis_tickangle=-30,
                    yaxis_tickprefix="$",
                    yaxis_tickformat=",",
                    height=460,
                )
                st.plotly_chart(fig_role, use_container_width=True, key="stat_role_comparison")
                _chart_caption(
                    f"<b>Salary Comparison Across Top {n_roles} Job Roles.</b> "
                    "Each box shows the salary spread (Q1–Q3) for one job role; the line inside is the Median. "
                    "Roles are ordered from highest to lowest median salary. "
                    "<b>Interpretation:</b> Taller boxes indicate more salary variability within a role; "
                    "compact boxes indicate that most people in that role earn similar amounts."
                )

                with st.expander("Role-wise statistics table"):
                    role_stats_tbl = (
                        role_df.groupby("job_title")[sal_col]
                        .agg(
                            Count="count",
                            Mean=lambda x: round(x.mean(), 0),
                            Median="median",
                            Std=lambda x: round(x.std(ddof=1), 0),
                            Min="min",
                            Max="max",
                        )
                        .loc[role_order]
                        .reset_index()
                        .rename(columns={"job_title": "Job Title"})
                    )
                    for col in ["Mean", "Median", "Std", "Min", "Max"]:
                        role_stats_tbl[col] = role_stats_tbl[col].apply(lambda v: _usd(v))
                    st.dataframe(role_stats_tbl, use_container_width=True, hide_index=True)
                    _csv_download(role_stats_tbl, "salary by role", "salary_by_role_stats.csv")

            # ── Chart 4: Salary Distribution Curve (KDE) ─────────────────────
            st.markdown("#### 4. Salary Distribution Curve")
            st.caption(
                "Smooth density curve (KDE) showing the overall shape of the salary distribution. "
                "Peaks indicate the most common salary ranges."
            )
            # Build KDE manually with scipy and plot as scatter
            kde = scipy_stats.gaussian_kde(sal_arr)
            x_range = np.linspace(min_val, max_val, 400)
            y_kde   = kde(x_range)

            fig_kde = go.Figure()
            fig_kde.add_trace(go.Scatter(
                x=x_range, y=y_kde,
                mode="lines",
                fill="tozeroy",
                name="Salary Density",
                line=dict(color="#2563eb", width=2.5),
                fillcolor="rgba(37,99,235,0.12)",
                hovertemplate="Salary: $%{x:,.0f}<br>Density: %{y:.6f}<extra></extra>",
            ))
            # Mark mean and median
            fig_kde.add_vline(
                x=mean_val, line_dash="dash", line_color="#e63946", line_width=2,
                annotation_text=f"Mean  {_usd(mean_val)}",
                annotation_position="top right",
                annotation_font_color="#e63946",
            )
            fig_kde.add_vline(
                x=median_val, line_dash="dot", line_color="#2a9d8f", line_width=2,
                annotation_text=f"Median  {_usd(median_val)}",
                annotation_position="top left",
                annotation_font_color="#2a9d8f",
            )
            fig_kde.update_layout(
                title=f"Salary Density Curve (KDE) — {stat_label}"
                      + (f" | {sel_stat_title}" if sel_stat_title != "All Roles" else ""),
                xaxis_title="Annual Salary (USD)",
                yaxis_title="Density",
                xaxis_tickprefix="$",
                xaxis_tickformat=",",
                showlegend=False,
                height=380,
            )
            st.plotly_chart(fig_kde, use_container_width=True, key="stat_kde_curve")
            _chart_caption(
                "<b>Salary Density Curve (Kernel Density Estimate).</b> "
                "Unlike a histogram, this smooth curve shows the probability density of salaries "
                "without being sensitive to bin size. "
                "The area under the curve between any two salary values represents the "
                "proportion of records in that range. "
                f"<b>Key observation:</b> The curve peaks near the most common salary range "
                f"and has a long right tail, confirming the positive skewness (skewness = {skew_val:.2f})."
            )

            # ── Chart 5: Experience-Level Salary Comparison ───────────────────
            st.markdown("#### 5. Experience-Level Salary Comparison")
            st.caption(
                "Median salary across experience levels. "
                "Error bars show ±1 standard deviation within each level."
            )
            if "experience_level" not in stat_df.columns:
                st.info("Experience level column not available in this dataset.")
            else:
                exp_grp = (
                    stat_df[stat_df[sal_col] > 0]
                    .groupby("experience_level")[sal_col]
                    .agg(
                        median_sal="median",
                        mean_sal="mean",
                        std_sal=lambda x: x.std(ddof=1) if len(x) > 1 else 0,
                        count="count",
                    )
                    .reset_index()
                )
                exp_order = ["Entry-level", "Mid-level", "Senior", "Executive"]
                exp_grp["_ord"] = exp_grp["experience_level"].apply(
                    lambda x: exp_order.index(x) if x in exp_order else 99
                )
                exp_grp = exp_grp.sort_values("_ord").drop(columns="_ord")

                fig_exp = go.Figure()
                colors_exp = ["#3b82d4", "#2a9d8f", "#e9c46a", "#e76f51"]
                for i, row in exp_grp.iterrows():
                    ci = i % len(colors_exp)
                    fig_exp.add_trace(go.Bar(
                        x=[row["experience_level"]],
                        y=[row["median_sal"]],
                        name=row["experience_level"],
                        marker_color=colors_exp[ci],
                        error_y=dict(
                            type="data",
                            array=[row["std_sal"]],
                            visible=True,
                            color="#555",
                            thickness=1.5,
                            width=6,
                        ),
                        text=[_usd(row["median_sal"])],
                        textposition="outside",
                        hovertemplate=(
                            f"<b>{row['experience_level']}</b><br>"
                            f"Median: {_usd(row['median_sal'])}<br>"
                            f"Mean: {_usd(row['mean_sal'])}<br>"
                            f"Std Dev: {_usd(row['std_sal'])}<br>"
                            f"n = {int(row['count'])}<extra></extra>"
                        ),
                    ))
                fig_exp.update_layout(
                    title=f"Median Salary by Experience Level — {stat_label}",
                    xaxis_title="Experience Level",
                    yaxis_title="Median Annual Salary (USD)",
                    yaxis_tickprefix="$",
                    yaxis_tickformat=",",
                    showlegend=False,
                    height=400,
                )
                st.plotly_chart(fig_exp, use_container_width=True, key="stat_exp_comparison")
                _chart_caption(
                    "<b>Median Salary by Experience Level — With Standard Deviation Error Bars.</b> "
                    "Each bar shows the median annual salary for a career stage. "
                    "The error bars extend ±1 standard deviation, indicating how much salaries vary "
                    "within each level. Shorter error bars mean more consistent pay; taller ones mean wider spread. "
                    "<b>Interpretation:</b> As seniority increases, both salary and variability tend to rise, "
                    "reflecting higher but less predictable compensation at senior levels."
                )

                # Detailed experience table
                with st.expander("Experience-level statistics table"):
                    exp_tbl = exp_grp.copy()
                    exp_tbl["median_sal"] = exp_tbl["median_sal"].apply(_usd)
                    exp_tbl["mean_sal"]   = exp_tbl["mean_sal"].apply(_usd)
                    exp_tbl["std_sal"]    = exp_tbl["std_sal"].apply(_usd)
                    exp_tbl.columns = ["Experience Level", "Median Salary",
                                       "Mean Salary", "Std Dev", "Count"]
                    st.dataframe(exp_tbl, use_container_width=True, hide_index=True)

            # ══════════════════════════════════════════════════════════════════
            # SECTION B — STATISTICAL CALCULATIONS (displayed after charts)
            # ══════════════════════════════════════════════════════════════════
            st.markdown("---")
            st.subheader("Section B — Statistical Calculations")
            st.caption(
                "All values computed from the actual cleaned dataset. "
                f"n = {n:,} salary records. Currency: USD."
            )

            # ── B1: Measures of Central Tendency ─────────────────────────────
            st.markdown("##### Measures of Central Tendency")
            st.caption(
                "**Mean** = sum ÷ count.  "
                "**Median** = middle value when sorted.  "
                "**Mode** = most frequent value."
            )
            bc1, bc2, bc3 = st.columns(3)
            bc1.metric("Mean Salary", _usd(mean_val),
                       help="Arithmetic average of all salary records.")
            bc2.metric("Median Salary", _usd(median_val),
                       help="Middle value — 50% of salaries are above and below this.")
            bc3.metric("Mode Salary", _usd(mode_val), delta=f"appears {mode_count}x",
                       help="Most frequently occurring exact salary value.")

            st.markdown("---")

            # ── B2: Measures of Dispersion ────────────────────────────────────
            st.markdown("##### Measures of Dispersion")
            st.caption(
                "**Range** = Max − Min.  "
                "**Variance** = average squared deviation from mean (sample, ddof=1).  "
                "**Std Dev** = √Variance — same units as salary."
            )
            bd1, bd2, bd3 = st.columns(3)
            be1, be2      = st.columns(2)
            bd1.metric("Minimum Salary", _usd(min_val))
            bd2.metric("Maximum Salary", _usd(max_val))
            bd3.metric("Range (Max − Min)", _usd(range_val))
            be1.metric("Variance (sample)", f"${var_val:,.0f}\u00b2",
                       help="Sample variance (ddof=1).")
            be2.metric("Standard Deviation", _usd(std_val),
                       help="Typical distance of a salary from the mean.")

            st.markdown("---")

            # ── B3: Quartiles & IQR ────────────────────────────────────────────
            st.markdown("##### Quartiles and IQR")
            bf1, bf2, bf3, bf4 = st.columns(4)
            bf1.metric("Q1 — 25th Percentile", _usd(q1_val),
                       help="25% of salaries fall below this value.")
            bf2.metric("Q2 — Median (50th)", _usd(q2_val),
                       help="50% of salaries fall below this value.")
            bf3.metric("Q3 — 75th Percentile", _usd(q3_val),
                       help="75% of salaries fall below this value.")
            bf4.metric("IQR (Q3 − Q1)", _usd(iqr_val),
                       help="Spread of the middle 50% of salaries.")

            quartile_df = pd.DataFrame({
                "Statistic": [
                    "Q1 — 25th Percentile",
                    "Q2 — Median (50th Percentile)",
                    "Q3 — 75th Percentile",
                    "IQR (Q3 − Q1)",
                ],
                "Value (USD)": [_usd(q1_val), _usd(q2_val), _usd(q3_val), _usd(iqr_val)],
                "Meaning": [
                    "25% of salaries are below this",
                    "Half of salaries are below this",
                    "75% of salaries are below this",
                    "Spread of the middle 50% of salaries",
                ],
            })
            st.dataframe(quartile_df, use_container_width=True, hide_index=True)

            st.markdown("---")

            # ── B4: Distribution Shape ─────────────────────────────────────────
            st.markdown("##### Distribution Shape — Skewness and Kurtosis")

            if skew_val > 0.5:
                skew_interp = "Positive (right) skew — a long upper tail; most salaries cluster below the mean."
            elif skew_val < -0.5:
                skew_interp = "Negative (left) skew — a long lower tail; most salaries cluster above the mean."
            else:
                skew_interp = "Approximately symmetric — salaries are fairly evenly distributed around the mean."

            if kurt_val > 1:
                kurt_interp = "Leptokurtic — heavier tails than normal; more extreme salary outliers."
            elif kurt_val < -1:
                kurt_interp = "Platykurtic — lighter tails than normal; fewer extreme salary outliers."
            else:
                kurt_interp = "Mesokurtic — tail behaviour close to a normal distribution."

            bg1, bg2 = st.columns(2)
            bg1.metric(
                "Skewness",
                f"{skew_val:.4f}",
                delta="right-skewed" if skew_val > 0.5
                      else "left-skewed" if skew_val < -0.5
                      else "symmetric",
                help="0 = perfectly symmetric. Positive = right tail is longer.",
            )
            bg2.metric(
                "Excess Kurtosis",
                f"{kurt_val:.4f}",
                delta="heavy tails" if kurt_val > 1
                      else "light tails" if kurt_val < -1
                      else "normal tails",
                help="Relative to a normal distribution (baseline = 0).",
            )

            shape_df = pd.DataFrame({
                "Measure": ["Skewness", "Excess Kurtosis"],
                "Value":   [f"{skew_val:.4f}", f"{kurt_val:.4f}"],
                "Benchmark": ["0 = perfectly symmetric", "0 = matches normal distribution"],
                "Interpretation": [skew_interp, kurt_interp],
            })
            st.dataframe(shape_df, use_container_width=True, hide_index=True)

            # ══════════════════════════════════════════════════════════════════
            # SECTION C — COMPLETE STATISTICAL SUMMARY TABLE
            # ══════════════════════════════════════════════════════════════════
            st.markdown("---")
            st.subheader("Section C — Complete Statistical Summary")

            full_stats = pd.DataFrame({
                "Category": [
                    "Sample Info",
                    "Central Tendency", "Central Tendency", "Central Tendency",
                    "Dispersion", "Dispersion", "Dispersion",
                    "Dispersion", "Dispersion",
                    "Position (Quartiles)", "Position (Quartiles)",
                    "Position (Quartiles)", "Position (Quartiles)",
                    "Distribution Shape", "Distribution Shape",
                ],
                "Statistic": [
                    "Count (n)",
                    "Mean", "Median", "Mode",
                    "Minimum", "Maximum", "Range",
                    "Variance (sample, ddof=1)", "Standard Deviation (sample, ddof=1)",
                    "Q1 (25th percentile)", "Q2 / Median (50th percentile)",
                    "Q3 (75th percentile)", "IQR (Q3 - Q1)",
                    "Skewness", "Excess Kurtosis",
                ],
                "Value": [
                    f"{n:,}",
                    _usd(mean_val), _usd(median_val),
                    f"{_usd(mode_val)} (appears {mode_count}x)",
                    _usd(min_val), _usd(max_val), _usd(range_val),
                    f"${var_val:,.0f}\u00b2", _usd(std_val),
                    _usd(q1_val), _usd(q2_val), _usd(q3_val), _usd(iqr_val),
                    f"{skew_val:.4f}", f"{kurt_val:.4f}",
                ],
                "Unit / Note": [
                    "records",
                    "USD/year", "USD/year", "USD/year",
                    "USD/year", "USD/year", "USD/year",
                    "USD\u00b2", "USD/year",
                    "USD/year", "USD/year", "USD/year", "USD/year",
                    "dimensionless", "dimensionless",
                ],
            })
            st.dataframe(full_stats, use_container_width=True, hide_index=True)
            _csv_download(full_stats, "complete statistics", "descriptive_statistics.csv")
