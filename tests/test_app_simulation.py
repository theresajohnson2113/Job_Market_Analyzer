"""tests/test_app_simulation.py — simulates every dashboard tab without Streamlit."""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import io
import plotly.graph_objects as go

ds  = pd.read_csv("data/cleaned/ds_salaries_clean.csv")
jid = pd.read_csv("data/cleaned/jobs_in_data_clean.csv")
enr = pd.read_csv("data/cleaned/job_enriched_clean.csv")

PASS, FAIL = 0, 0

def chk(label, fn):
    global PASS, FAIL
    try:
        fn()
        PASS += 1
        print(f"  OK   {label}")
    except Exception as e:
        FAIL += 1
        import traceback
        print(f"  FAIL {label}: {e}")
        traceback.print_exc()

# --- filter helpers ---
def apply_sal(df, years, exp, sizes, settings=None):
    if years and "work_year" in df.columns:
        df = df[df["work_year"].isin(years)]
    if exp and "experience_level" in df.columns:
        df = df[df["experience_level"].isin(exp)]
    if sizes and "company_size" in df.columns:
        df = df[df["company_size"].isin(sizes)]
    if settings and "work_setting" in df.columns:
        df = df[df["work_setting"].isin(settings)]
    return df

def apply_post(df, countries, levels, types):
    if countries and "search_country" in df.columns:
        df = df[df["search_country"].isin(countries)]
    if levels and "job_level" in df.columns:
        df = df[df["job_level"].isin(levels)]
    if types and "job_type" in df.columns:
        df = df[df["job_type"].isin(types)]
    return df

ds_f  = apply_sal(ds.copy(), [2022, 2023], ["Senior", "Mid-level"], ["M", "L"])
jid_f = apply_sal(jid.copy(), [2022, 2023], ["Senior"], ["M"], ["Remote", "In-person"])
enr_f = apply_post(enr.copy(), ["United States"], ["Mid Senior"], ["Onsite"])
print(f"Filtered: ds={len(ds_f)}, jid={len(jid_f)}, enr={len(enr_f)}")

# --- Tab 1: KPIs + charts ---
print("\n=== Tab 1: Home ===")
from modules.eda import (
    total_job_postings, top_hiring_countries, chart_top_job_titles, chart_top_categories
)
from modules.salary_analysis import salary_overview
from modules.skill_analysis import top_skills

def t_kpis():
    total = total_job_postings(enr)
    sk = top_skills(enr, 1)["skill"].iloc[0].title()
    ov = salary_overview(ds, jid)
    med = int(ov["ds_salaries"]["median"])
    country = top_hiring_countries(enr, 1)["label"].iloc[0]
    print(f"      postings={total}, top_skill={sk}, median=${med:,}, country={country}")

def assert_(cond):
    assert cond

chk("KPIs compute correctly", t_kpis)
chk("chart_top_job_titles (filtered)",  lambda: assert_(isinstance(chart_top_job_titles(enr_f, 10), go.Figure)))
chk("chart_top_categories (filtered)", lambda: assert_(isinstance(chart_top_categories(jid_f, 10), go.Figure)))

# --- Tab 2: Job Market ---
print("\n=== Tab 2: Job Market ===")
from modules.eda import chart_top_countries, chart_experience_distribution, top_hiring_locations
chk("chart_top_countries",           lambda: assert_(isinstance(chart_top_countries(enr_f, 10), go.Figure)))
chk("chart_experience_dist (ds)",    lambda: assert_(isinstance(chart_experience_distribution(ds_f, "ds"), go.Figure)))
chk("chart_experience_dist (jid)",   lambda: assert_(isinstance(chart_experience_distribution(jid_f, "jid"), go.Figure)))
def t_loc():
    loc = top_hiring_locations(enr_f, 15)
    print(f"      location rows={len(loc)}")
chk("top_hiring_locations (filtered)", t_loc)

# --- Tab 3: Skill Demand ---
print("\n=== Tab 3: Skill Demand ===")
from modules.skill_analysis import (
    chart_top_skills, chart_skill_categories, chart_skills_by_level,
    skills_by_category_summary, top_skills as get_top_skills,
    chart_cooccurrence, cooccurring_skills
)
chk("chart_top_skills",         lambda: assert_(isinstance(chart_top_skills(enr, 20), go.Figure)))
chk("chart_skill_categories",   lambda: assert_(isinstance(chart_skill_categories(enr), go.Figure)))
chk("chart_skills_by_level",    lambda: assert_(isinstance(chart_skills_by_level(enr, 10), go.Figure)))
chk("chart_cooccurrence",       lambda: assert_(isinstance(chart_cooccurrence(enr, 20), go.Figure)))
def t_cat():
    cat = skills_by_category_summary(enr)
    sk50 = get_top_skills(enr, 50)
    print(f"      category rows={len(cat)}, top50={len(sk50)}")
chk("category summary + top50", t_cat)

# --- Tab 4: Salary ---
print("\n=== Tab 4: Salary ===")
from modules.salary_analysis import (
    chart_salary_distribution, chart_salary_by_experience,
    chart_salary_by_company_size, chart_salary_by_title,
    chart_salary_by_country, chart_salary_trend,
    salary_by_experience, salary_overview as sal_ov
)
def t_sal_kpis():
    ov = sal_ov(ds_f, jid_f)
    for src in ["ds_salaries", "jobs_in_data"]:
        s = ov.get(src, {})
        if s:
            print(f"      {src}: median=${int(s.get('median',0)):,}, n={s.get('count',0)}")
chk("salary KPIs (filtered)", t_sal_kpis)
chk("chart_salary_dist (ds)",     lambda: assert_(isinstance(chart_salary_distribution(ds_f, "ds"), go.Figure)))
chk("chart_salary_dist (jid)",    lambda: assert_(isinstance(chart_salary_distribution(jid_f, "jid"), go.Figure)))
chk("chart_salary_by_exp (ds)",   lambda: assert_(isinstance(chart_salary_by_experience(ds_f, "ds"), go.Figure)))
chk("chart_salary_by_size (ds)",  lambda: assert_(isinstance(chart_salary_by_company_size(ds_f, "ds"), go.Figure)))
chk("chart_salary_by_title (ds)", lambda: assert_(isinstance(chart_salary_by_title(ds_f, 10, "ds"), go.Figure)))
chk("chart_salary_by_country",    lambda: assert_(isinstance(chart_salary_by_country(ds_f, "company_location", 10, "ds"), go.Figure)))
chk("chart_salary_trend",         lambda: assert_(isinstance(chart_salary_trend(ds_f, jid_f), go.Figure)))
def t_exp_tbl():
    tbl = salary_by_experience(ds_f, "ds")
    print(f"      exp table rows={len(tbl)}")
chk("salary_by_experience table", t_exp_tbl)

# --- Tab 5: Remote Work ---
print("\n=== Tab 5: Remote Work ===")
from modules.eda import chart_remote_trend, chart_work_setting, chart_work_type
from modules.salary_analysis import chart_salary_by_work_setting, chart_salary_by_remote_ratio
chk("chart_remote_trend",           lambda: assert_(isinstance(chart_remote_trend(ds_f), go.Figure)))
chk("chart_work_setting",           lambda: assert_(isinstance(chart_work_setting(jid_f), go.Figure)))
chk("chart_work_type",              lambda: assert_(isinstance(chart_work_type(enr), go.Figure)))
chk("chart_salary_by_work_setting", lambda: assert_(isinstance(chart_salary_by_work_setting(jid_f), go.Figure)))
chk("chart_salary_by_remote_ratio", lambda: assert_(isinstance(chart_salary_by_remote_ratio(ds_f), go.Figure)))

# --- Tab 6: Skill Gap ---
print("\n=== Tab 6: Skill Gap ===")
from modules.skill_analysis import build_tfidf_model, skill_gap, chart_skill_gap
model = build_tfidf_model(enr)
def t_gap():
    r = skill_gap("Python, SQL, Tableau", enr, model=model, n_jobs=5, top_n_gap=10)
    assert len(r["user_skills"]) == 3
    assert isinstance(r["matched_jobs"], pd.DataFrame)
    user_set = {"python", "sql", "tableau"}
    for s in r["missing_skills"]:
        assert s not in user_set, f"{s} in user skills but listed as missing"
    print(f"      missing[:3]={r['missing_skills'][:3]}, jobs={len(r['matched_jobs'])}")
    return r
gap_res = chk("skill_gap normal case", t_gap)

def t_gap_oov():
    r = skill_gap("xyzfake999", enr, model=model, n_jobs=3)
    oov = all(s == 0.0 for s in r["match_scores"])
    print(f"      OOV all_zero={oov}")
    assert oov
chk("skill_gap OOV warning path", t_gap_oov)

# chart_skill_gap requires the actual result dict
if gap_res is not None:
    # re-run to get the dict back (chk swallows return)
    r2 = skill_gap("Python, SQL, Tableau", enr, model=model, n_jobs=5, top_n_gap=10)
    chk("chart_skill_gap", lambda: assert_(isinstance(chart_skill_gap(r2), go.Figure)))
chk("chart_skill_gap empty", lambda: assert_(isinstance(chart_skill_gap({"gap_df": pd.DataFrame()}), go.Figure)))

# --- CSV download ---
print("\n=== CSV Download ===")
def t_csv():
    buf = io.StringIO()
    enr.head(10).to_csv(buf, index=False)
    assert len(buf.getvalue()) > 0
chk("CSV buffer generation", t_csv)

# --- Empty filter safety ---
print("\n=== Empty Filter Safety ===")
ds_empty  = apply_sal(ds.copy(), [9999], [], [])
enr_empty = apply_post(enr.copy(), ["Narnia"], [], [])
print(f"  Empty filter sizes: ds={len(ds_empty)}, enr={len(enr_empty)}")
chk("chart_salary_dist (empty df no crash)",  lambda: assert_(isinstance(chart_salary_distribution(ds_empty, "empty"), go.Figure)))
chk("chart_top_job_titles (empty df no crash)", lambda: assert_(isinstance(chart_top_job_titles(enr_empty, 10), go.Figure)))

# --- Job search simulation ---
print("\n=== Job Search ===")
def t_search():
    term = "data engineer"
    mask = (
        enr["job_title"].str.contains(term, case=False, na=False) |
        enr["company"].str.contains(term, case=False, na=False)
    )
    result = enr[mask]
    print(f"      '{term}' matches: {len(result)}")
    assert len(result) > 0
chk("job search by title", t_search)

print(f"\n=== SUMMARY: {PASS} passed, {FAIL} failed ===")
