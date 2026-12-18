# AI-Powered Job Market and Skill Gap Analyzer
## Project Plan

---

## 1. Objectives

1. Analyze current job market trends across Data Science, ML, Engineering, and Analytics roles.
2. Identify in-demand skills extracted from real job postings.
3. Visualize salary trends across experience levels, company sizes, and geographies.
4. Detect skill gaps between skills demanded in actual job postings and a user-entered candidate skill list.
5. Provide an interactive dashboard for exploring job market insights.
6. Recommend top skills to acquire based on job category and experience level using TF-IDF and cosine similarity.
7. Optionally predict salary ranges using a Random Forest model (time-permitting).

---

## 2. Datasets

| File | Rows | Key Fields |
|------|------|------------|
| `ds_salaries.csv` | 3,755 | work_year, experience_level (EN/MI/SE/EX), employment_type, job_title, salary_in_usd, company_location, company_size, remote_ratio |
| `jobs_in_data.csv` | 9,355 | work_year, job_title, job_category, salary_in_usd, experience_level (verbose), work_setting, company_location, company_size |
| `job_postings.csv` | 12,217 | job_link, job_title, company, job_location, job_level, job_type, search_country |
| `job_skills.csv` | 12,217 | job_link, job_skills (comma-separated) |
| `job_summary.csv` | 12,217 | job_link, job_summary (full text) |

**Dataset Connections:**
- `job_postings`, `job_skills`, and `job_summary` share the same `job_link` key — 100% overlap (12,217 rows each). These three are merged into a single enriched postings dataset.
- `ds_salaries` and `jobs_in_data` both contain salary + experience + job_title fields. **Before combining them**, overlap will be checked by comparing (work_year, job_title, salary_in_usd, experience_level, company_location) tuples. The two datasets will be **kept separate for analysis** and only combined if confirmed non-overlapping, to avoid double-counting salary statistics.

---

## 3. Architecture

```
data/                        ← raw CSVs (read-only)
data/cleaned/                ← cleaned, normalized outputs
modules/
  data_cleaning.py           ← ETL pipeline
  eda.py                     ← exploratory analysis helpers
  skill_analysis.py          ← skill extraction & gap analysis
  salary_analysis.py         ← salary trends & predictions
  ml_model.py                ← skill recommender / gap classifier
assets/                      ← logo, CSS overrides
app.py                       ← Streamlit multi-page app
requirements.txt
README.md
plan.md
presentation.txt
```

---

## 4. Methodology

### 4.1 Data Cleaning (modules/data_cleaning.py)
- Normalize column names (lowercase, underscores).
- Decode experience level abbreviations in ds_salaries (EN→Entry-level, MI→Mid-level, SE→Senior, EX→Executive).
- Normalize employment_type abbreviations (FT→Full-time, CT→Contract, FL→Freelance, PT→Part-time).
- Remove exact duplicates within each dataset independently (1,171 in ds_salaries; 4,014 in jobs_in_data).
- Check overlap between ds_salaries and jobs_in_data before any union; keep them separate unless confirmed safe.
- Handle 5 missing job_skills rows by filling with empty string.
- Handle 1 missing job_location row by filling with "Unknown".
- Parse job_location into city/state/country components where possible.
- Standardize salary to USD integers.
- Preserve all original CSV files; save cleaned versions to `data/cleaned/`.

### 4.2 Exploratory Data Analysis (modules/eda.py)
- Distribution of job titles, categories, and levels.
- Year-over-year salary growth per role.
- Remote vs. in-person vs. hybrid trends over time.
- Top hiring countries and cities from job postings.

### 4.3 Skill Analysis (modules/skill_analysis.py) ← **Core module — highest priority**
- Explode comma-separated `job_skills` into one-skill-per-row.
- Count skill frequency overall and per job category / job level.
- Identify top-N skills per experience level.
- **Skill Gap Analyzer**: user enters their own skills as a comma-separated list.
  - The system compares user skills against skills demanded in real job postings.
  - **Note**: we do NOT have a dataset of candidates' existing skills. The user's input is the only source of candidate skills.
  - TF-IDF vectors are built from the job_skills corpus. Cosine similarity ranks which postings best match the user.
  - Missing skills (demanded but not in user list) are surfaced as the skill gap.
- Job Recommendation: return top-matching job postings for the user's skill set.

### 4.4 Salary Analysis (modules/salary_analysis.py)
- Median / mean salary by: job_title, experience_level, company_size, work_setting, country, year.
- Salary growth trend (2020–2023) per category (using ds_salaries and jobs_in_data independently).
- Box plots and bar charts per dimension.

### 4.5 ML Model (modules/ml_model.py) ← **Optional — implement only if time permits**
- Feature engineering: encode job_category, experience_level, company_size, work_setting.
- Train a Random Forest Regressor to predict salary_in_usd.
- Evaluate with cross-validation; report actual RMSE and R² after testing — no performance is guaranteed upfront.
- Skill recommender fallback: if ML is not completed, the TF-IDF cosine similarity from skill_analysis.py serves as the recommender.

### 4.6 Streamlit App (app.py)
Multi-tab dashboard (tabs ordered by priority):
1. **Overview** — dataset stats, KPIs (total jobs, avg salary, top skill, top country).
2. **Skill Gap Analyzer** — user enters their skills → gap vs. job postings shown; top matching jobs listed.
3. **Skill Analysis** — skill frequency bar charts per category and level.
4. **Salary Explorer** — interactive filters, trend charts (from salary datasets).
5. **Job Postings** — searchable postings table with skill tags.
6. **Predictions** *(optional)* — salary estimator form using ml_model.py if implemented.

---

## 5. Implementation Steps

| # | Step | Owner | Status |
|---|------|--------|--------|
| 1 | Dataset inspection | Member 1 | ✅ Done |
| 2 | plan.md + presentation.txt | Member 1 | ✅ Done |
| 3 | Project structure setup | Member 2 | ⬜ Pending |
| 4 | requirements.txt + environment | Member 2 | ⬜ Pending |
| 5 | modules/data_cleaning.py | Member 2 | ⬜ Pending |
| 6 | modules/eda.py | Member 3 | ⬜ Pending |
| 7 | modules/skill_analysis.py | Member 3 | ⬜ Pending |
| 8 | modules/salary_analysis.py | Member 4 | ⬜ Pending |
| 9 | modules/ml_model.py | Member 4 | ⬜ Pending |
| 10 | app.py (Streamlit UI) | Members 1–4 | ⬜ Pending |
| 11 | README.md | Member 1 | ⬜ Pending |
| 12 | Testing & demo prep | All | ⬜ Pending |

---

## 6. Four-Member Task Allocation

### Member 1 — Project Lead & App Integration
- Dataset inspection and documentation.
- plan.md, presentation.txt, README.md.
- Streamlit app.py scaffolding and Overview tab.
- Final integration and UI polish.
- Demo preparation and presentation delivery.

### Member 2 — Data Engineering
- Project folder structure and environment setup.
- requirements.txt and dependency installation.
- modules/data_cleaning.py (full ETL pipeline).
- Salary Explorer tab in app.py.

### Member 3 — Skill & EDA Analysis
- modules/eda.py (distributions, trends).
- modules/skill_analysis.py (skill frequency, gap, co-occurrence).
- Skill Analysis and Skill Gap Analyzer tabs in app.py.
- Data visualizations using Plotly.

### Member 4 — ML & Predictions
- modules/salary_analysis.py (salary trends and statistics).
- modules/ml_model.py (Random Forest salary predictor, skill recommender).
- Predictions tab in app.py.
- Model evaluation and documentation.

---

## 7. Expected Outcomes

- A fully functional Streamlit dashboard deployable locally.
- Cleaned datasets in `data/cleaned/` ready for analysis (originals untouched).
- Insight reports: top skills demanded, salary benchmarks by role and level, remote/hybrid trend.
- **Skill Gap Analyzer**: compares user-entered skills against real job posting demands using TF-IDF + cosine similarity; surfaces missing skills and recommends matching jobs.
- Salary benchmark statistics (median/mean per dimension); no RMSE target is committed upfront.
- If Random Forest model is completed: actual RMSE and R² reported post-testing.
- A shareable project demonstrating an end-to-end data analytics pipeline achievable within 2 days.

---

## 8. Constraints and Assumptions

- Original CSV files are **read-only** and must not be modified.
- We do **not** have a dataset of candidates' existing skills — skill gap input comes solely from user-entered text.
- ds_salaries and jobs_in_data are treated as **separate salary sources** unless overlap analysis confirms they are safe to union.
- Random Forest salary prediction is **optional** (Day 2 stretch goal).
- All required packages (streamlit, pandas, numpy, plotly, scikit-learn) are already installed — no reinstallation needed.
- The project must be demo-ready within 2 days; scope is fixed to the six modules listed above.
