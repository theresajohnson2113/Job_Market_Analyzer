# AI-Powered Job Market and Skill Gap Analyzer

> An interactive data analytics application that analyzes the global data-science job market, identifies skill demand, computes skill gaps, and benchmarks salaries — built with Python, Pandas, Plotly, Scikit-learn, and Streamlit.

---

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [Objectives](#2-objectives)
3. [Dataset Descriptions](#3-dataset-descriptions)
4. [Technologies Used](#4-technologies-used)
5. [Project Folder Structure](#5-project-folder-structure)
6. [Data Cleaning Process](#6-data-cleaning-process)
7. [EDA Functionality](#7-eda-functionality)
8. [Skill Demand Analysis](#8-skill-demand-analysis)
9. [Salary Analysis](#9-salary-analysis)
10. [How to Install Dependencies](#10-how-to-install-dependencies)
11. [How to Execute the Project](#11-how-to-execute-the-project)
12. [Team](#12-team)

---

## 1. Project Overview

This MCA mini-project delivers a **complete end-to-end data analytics pipeline** over three real Kaggle datasets covering data-science job salaries (2020–2023) and LinkedIn job postings (Jan 2024).

The centrepiece feature is a **Skill Gap Analyzer** that accepts a user's self-reported skills, vectorises them with TF-IDF, and uses cosine similarity against 12,000+ real job postings to surface missing skills and recommend matching jobs.

A **Streamlit multi-tab dashboard** (`app.py`) exposes all analysis interactively.

---

## 2. Objectives

1. Analyze job market trends across Data Science, ML, Engineering, and Analytics roles.
2. Identify the most in-demand skills from real LinkedIn job postings.
3. Visualize salary trends across experience levels, company sizes, and geographies.
4. Detect skill gaps between skills demanded in job postings and a user-entered skill list.
5. Recommend matching jobs and missing skills using TF-IDF + cosine similarity.
6. Build an interactive Streamlit dashboard for all insights.
7. *(Optional Day 2)* Predict salary ranges using a Random Forest model.

---

## 3. Dataset Descriptions

| File | Records | Source | Key Fields |
|------|---------|--------|-----------|
| `data/ds_salaries.csv` | 3,755 | Kaggle — AI/ML Salaries | work_year (2020–2023), experience_level (EN/MI/SE/EX), employment_type, job_title, salary_in_usd, company_location, company_size, remote_ratio |
| `data/jobs_in_data.csv` | 9,355 | Kaggle — Jobs in Data | work_year, job_title, job_category, salary_in_usd, experience_level (verbose), work_setting, company_location |
| `data/job_postings.csv` | 12,217 | Kaggle — LinkedIn Job Postings | job_link, job_title, company, job_location, job_level, job_type, search_country |
| `data/job_skills.csv` | 12,217 | Same Kaggle dataset | job_link, job_skills (comma-separated) |
| `data/job_summary.csv` | 12,217 | Same Kaggle dataset | job_link, job_summary (full text) |

**Dataset linkage:**
- `job_postings`, `job_skills`, `job_summary` share `job_link` (100% overlap) — merged into `job_enriched_clean.csv`.
- `ds_salaries` and `jobs_in_data` are **kept as separate sources** for salary analysis. Overlap check confirmed zero exact key overlap — they can be unioned if needed but are reported independently to prevent misinterpretation.

---

## 4. Technologies Used

| Technology | Role |
|-----------|------|
| Python 3.13 | Core language |
| Pandas 3.x | Data loading, cleaning, transformation, merging |
| NumPy 2.x | Numerical operations |
| Streamlit 1.68 | Interactive web dashboard |
| Plotly 7.x | Interactive charts (bar, line, pie, histogram, scatter) |
| Scikit-learn 1.8 | TfidfVectorizer, cosine_similarity, (optional) RandomForest |
| IBM Bob | AI-assisted code generation and planning |

---

## 5. Project Folder Structure

```
Job_Market_Analyzer/
│
├── data/                          <- Raw CSVs (read-only, never modified)
│   ├── ds_salaries.csv
│   ├── jobs_in_data.csv
│   ├── job_postings.csv
│   ├── job_skills.csv
│   ├── job_summary.csv
│   └── cleaned/                   <- Cleaned, normalized outputs
│       ├── ds_salaries_clean.csv
│       ├── jobs_in_data_clean.csv
│       ├── job_enriched_clean.csv
│       └── salary_overlap_report.txt
│
├── modules/
│   ├── __init__.py
│   ├── data_cleaning.py           <- ETL pipeline
│   ├── eda.py                     <- Exploratory analysis
│   ├── skill_analysis.py          <- TF-IDF skill gap & recommender (CORE)
│   ├── salary_analysis.py         <- Salary benchmarks
│   └── ml_model.py                <- (Day 2 stretch — Random Forest)
│
├── reports/
│   └── visualizations/            <- 24 saved HTML charts
│
├── assets/                        <- Static assets for Streamlit
│
├── app.py                         <- Streamlit multi-tab dashboard
├── main.py                        <- CLI analysis runner (non-Streamlit)
├── requirements.txt
├── plan.md
├── presentation.txt
└── README.md
```

---

## 6. Data Cleaning Process

**Module:** [`modules/data_cleaning.py`](modules/data_cleaning.py)

Run with: `python modules/data_cleaning.py`

| Step | Description |
|------|-------------|
| Column normalisation | Lowercase column names, replace spaces/dashes with underscores |
| Abbreviation decoding | EN→Entry-level, MI→Mid-level, SE→Senior, EX→Executive; FT→Full-time, CT→Contract, FL→Freelance, PT→Part-time |
| Duplicate removal | 1,171 exact duplicates removed from ds_salaries (31.2%); 4,014 from jobs_in_data (42.9%) |
| Missing values | 1 missing job_location filled with "Unknown"; 5 missing job_skills filled with "" |
| Salary validation | Non-positive salary_in_usd rows dropped (none found in these datasets) |
| Merge (enriched) | job_postings + job_skills + job_summary merged on job_link |
| Location parsing | job_location split into job_city / job_state_or_region / job_country_raw |
| Overlap check | ds_salaries vs jobs_in_data: **zero exact key overlap** (safe to union; kept separate by policy) |
| Output | 3 cleaned CSVs saved to `data/cleaned/` |

**Before / After:**

| Dataset | Raw | Cleaned | Removed |
|---------|-----|---------|---------|
| ds_salaries | 3,755 | 2,584 | 1,171 |
| jobs_in_data | 9,355 | 5,341 | 4,014 |
| job_enriched | 12,217 | 12,217 | 0 |

---

## 7. EDA Functionality

**Module:** [`modules/eda.py`](modules/eda.py)

| Function | Returns | Dataset |
|----------|---------|---------|
| `total_job_postings(enr)` | int | job_enriched |
| `top_job_titles(enr, n)` | DataFrame | job_enriched |
| `top_job_categories(jid, n)` | DataFrame | jobs_in_data |
| `top_hiring_locations(enr, n)` | DataFrame | job_enriched |
| `top_hiring_countries(enr, n)` | DataFrame | job_enriched |
| `experience_distribution(df)` | DataFrame | any salary df |
| `work_setting_distribution(jid)` | DataFrame | jobs_in_data |
| `work_type_distribution(enr)` | DataFrame | job_enriched |
| `remote_ratio_distribution(ds)` | DataFrame | ds_salaries |
| `yearly_job_counts(jid)` | DataFrame | jobs_in_data |
| `yearly_salary_trend(ds, jid)` | dict of DataFrames | both (independent) |

**Charts produced:** 9 Plotly figures (bar, pie, line, stacked bar).

**Key findings:**
- 12,217 job postings from LinkedIn (Jan 2024); 84% from United States.
- Top role: **Senior Data Engineer** (288 postings).
- Experience: 60.1% Senior, 25.7% Mid-level, 10.4% Entry-level (ds_salaries).
- Median salary grew from $74,130 (2020) to $140,000 (2023) in ds_salaries.
- 99.8% of 2024 LinkedIn postings list as **Onsite** (vs 46.9% remote in salary data from 2020–2023).

---

## 8. Skill Demand Analysis

**Module:** [`modules/skill_analysis.py`](modules/skill_analysis.py)

| Function | Description |
|----------|-------------|
| `extract_skills(enr)` | Flatten all comma-separated skills into a Series |
| `skill_frequency(enr, n)` | Count and percentage per skill |
| `top_skills(enr, n)` | Top-N skills by frequency |
| `categorize_skills(enr)` | Assign each skill to a category |
| `skills_by_category_summary(enr)` | Aggregate by category |
| `skills_by_job_category(enr, n)` | Pivot: skill vs job_category |
| `skills_by_experience_level(enr, n)` | Pivot: skill vs job_level |
| `cooccurring_skills(enr, top_n, min_cooc)` | Frequently co-occurring skill pairs |
| `build_tfidf_model(enr)` | Fit TF-IDF over skills corpus |
| `skill_gap(user_skills, enr, model, ...)` | Compute gap + return matching jobs |

**Skill Gap Analyzer:**
> User inputs a comma-separated skill list at runtime.
> The system compares these skills against skills demanded in real job postings using TF-IDF + cosine similarity.
> Missing skills and top-N matching jobs are returned.
> **No candidate skills dataset is used** — user input is the only source of candidate data.

**Key findings (top 5 skills):** Python (4,810), SQL (4,610), Data Analysis (3,293), Machine Learning (2,684), Communication (2,506).

**Skill category split:** Programming 52.4%, Other 22%, Analytics & BI 7%, Soft Skills 5%, Data Engineering 4.1%.

---

## 9. Salary Analysis

**Module:** [`modules/salary_analysis.py`](modules/salary_analysis.py)

| Function | Description |
|----------|-------------|
| `salary_overview(ds, jid)` | High-level KPIs for each dataset independently |
| `salary_by_job_title(df, n, label)` | Median/mean per top-N job titles |
| `salary_by_experience(df, label)` | Median/mean per experience level |
| `salary_by_company_size(df, label)` | Median/mean per company size |
| `salary_by_country(df, col, n, label)` | Median/mean per top-N countries |
| `salary_by_work_setting(jid)` | Median/mean per work setting (jobs_in_data) |
| `salary_by_remote_ratio(ds)` | Median/mean per remote ratio (ds_salaries) |
| `yearly_salary_trend(df, label)` | Year-wise trend for a single dataset |
| `salary_distribution_stats(df, label)` | Descriptive statistics |

**Key findings:**
- ds_salaries: median $130,000, mean $133,409, range $5,132–$450,000.
- jobs_in_data: median $140,000, mean $146,258, range $15,000–$450,000.
- Experience premium: Entry-level median ~$62K vs Executive median ~$190K (ds_salaries).
- Medium companies pay highest median ($137K vs $100K for large, $63K for small).
- Remote workers earn slightly less median ($130K) than onsite ($137.5K) in ds_salaries.

---

## 10. How to Install Dependencies

All packages are already installed in this environment. If running on a fresh system:

```bash
pip install -r requirements.txt
```

**requirements.txt contents:**
```
streamlit>=1.28.0
pandas>=2.0.0
numpy>=1.24.0
plotly>=5.17.0
scikit-learn>=1.3.0
```

---

## 11. How to Execute the Project

### Step 1 — Run data cleaning (if cleaned files are missing)
```bash
python modules/data_cleaning.py
```

### Step 2 — Run the CLI analysis runner (prints full summary)
```bash
python main.py

# With skill-gap demo:
python main.py --skills "Python, SQL, Tableau"
```

### Step 3 — Export all 24 charts to reports/visualizations/
Charts are already saved. To regenerate:
```bash
python -c "
import pandas as pd
from modules.eda import *; from modules.skill_analysis import *; from modules.salary_analysis import *
ds = pd.read_csv('data/cleaned/ds_salaries_clean.csv')
jid = pd.read_csv('data/cleaned/jobs_in_data_clean.csv')
enr = pd.read_csv('data/cleaned/job_enriched_clean.csv')
# call chart functions and fig.write_html(...)
"
```

### Step 4 — Launch the Streamlit dashboard
```bash
# Option A — if streamlit is on PATH
streamlit run app.py

# Option B — always works
python -m streamlit run app.py
```

The app opens at **http://localhost:8501**.

---

## 13. Streamlit Dashboard

### Tabs

| Tab | Contents |
|-----|----------|
| 🏠 **Home** | KPI cards (total postings, top skill, median salary, top country), summary charts, dataset overview table |
| 📊 **Job Market** | Top job titles, job categories, hiring countries, experience distribution, top cities |
| 🛠️ **Skill Demand** | Top 20 skills, skill category pie chart, skills by job level, co-occurrence chart, top-50 skills table |
| 💰 **Salary** | Salary KPIs, distribution histogram, year trend, by experience, by company size, by title, by country |
| 🌐 **Remote Work** | Remote/hybrid/onsite trend, work setting distribution, salary comparisons by work type |
| 🔍 **Skill Gap** | Enter your skills → missing skills chart + gap table + matched job postings + full postings browser |

### Sidebar Filters

| Filter | Applies To |
|--------|-----------|
| Year (2020–2023) | Salary & Remote Work tabs |
| Experience Level | Salary & Remote Work tabs |
| Company Size (S/M/L) | Salary & Remote Work tabs |
| Work Setting | Salary tab (jobs_in_data only) |
| Country | Job Market & Skill Gap tabs |
| Job Level | Job Market tab |
| Job Type (Onsite/Hybrid/Remote) | Job Market tab |

### Performance

- All CSV data loaded once via `@st.cache_data`.
- TF-IDF model (18,783 vocabulary, 12,212 rows) built once at startup (~3.5 s), cached.
- Skill co-occurrence computed once and cached.
- Skill gap analysis on a pre-built model: ~0.1 s per query.

### Downloads

Every section offers a **Download CSV** button for the data shown:
- Hiring locations, skill categories, top-50 skills
- Salary by experience table
- Skill gap results, matched job postings
- Filtered job postings from the browser

---

## 12. Team

| Member | Role |
|--------|------|
| Member 1 | Project Lead, Documentation, App Integration |
| Member 2 | Data Engineering, data_cleaning.py, Salary Explorer tab |
| Member 3 | Skill & EDA Analysis, skill_analysis.py, eda.py, Skill Gap tab |
| Member 4 | Salary Analysis, salary_analysis.py, Predictions tab |

---

## Notes
- Original CSV files in `data/` are **never modified**.
- Cleaned files are in `data/cleaned/`.
- `ds_salaries` and `jobs_in_data` are always treated as **separate salary sources**.
- Skill gap input comes from **user-entered text only** — no candidate skills dataset exists.
- Random Forest salary predictor (`ml_model.py`) is a Day 2 stretch goal.
