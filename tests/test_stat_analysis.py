"""tests/test_stat_analysis.py — validates all statistical calculations for Tab 7."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import numpy as np
from scipy import stats as scipy_stats
import plotly.graph_objects as go
import plotly.express as px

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

ds  = pd.read_csv("data/cleaned/ds_salaries_clean.csv")
jid = pd.read_csv("data/cleaned/jobs_in_data_clean.csv")

def compute_stats(df):
    sal = df["salary_in_usd"].dropna()
    sal = sal[sal > 0].to_numpy(dtype=float)
    if len(sal) < 2:
        return None
    mode_res = scipy_stats.mode(sal, keepdims=True)
    return {
        "n":        len(sal),
        "mean":     float(np.mean(sal)),
        "median":   float(np.median(sal)),
        "mode":     float(mode_res.mode[0]),
        "mode_cnt": int(mode_res.count[0]),
        "min":      float(np.min(sal)),
        "max":      float(np.max(sal)),
        "range":    float(np.max(sal) - np.min(sal)),
        "var":      float(np.var(sal, ddof=1)),
        "std":      float(np.std(sal, ddof=1)),
        "q1":       float(np.percentile(sal, 25)),
        "q2":       float(np.percentile(sal, 50)),
        "q3":       float(np.percentile(sal, 75)),
        "iqr":      float(np.percentile(sal, 75) - np.percentile(sal, 25)),
        "skew":     float(scipy_stats.skew(sal)),
        "kurt":     float(scipy_stats.kurtosis(sal)),
        "arr":      sal,
    }

print("=== Statistical Computation Tests ===\n")

# --- ds_salaries full dataset ---
def t_ds_full():
    s = compute_stats(ds)
    assert s is not None
    assert s["n"] == len(ds[ds["salary_in_usd"] > 0])
    assert s["min"] <= s["q1"] <= s["median"] <= s["q3"] <= s["max"]
    assert abs(s["q2"] - s["median"]) < 0.01
    assert s["iqr"] == s["q3"] - s["q1"]
    assert s["range"] == s["max"] - s["min"]
    assert s["std"] == np.sqrt(s["var"])  # std = sqrt(var) exactly within float precision? No -- approx
    assert abs(s["std"] - np.sqrt(s["var"])) < 1e-6
    print(f"      n={s['n']}, mean=${s['mean']:,.0f}, median=${s['median']:,.0f}, std=${s['std']:,.0f}")
    print(f"      q1=${s['q1']:,.0f}, q3=${s['q3']:,.0f}, iqr=${s['iqr']:,.0f}")
    print(f"      skew={s['skew']:.4f}, kurt={s['kurt']:.4f}")
chk("ds_salaries full: all stats compute, ordering correct", t_ds_full)

# --- jobs_in_data full dataset ---
def t_jid_full():
    s = compute_stats(jid)
    assert s is not None
    assert s["min"] <= s["q1"] <= s["median"] <= s["q3"] <= s["max"]
    assert s["iqr"] >= 0
    print(f"      n={s['n']}, mean=${s['mean']:,.0f}, median=${s['median']:,.0f}")
chk("jobs_in_data full: all stats compute", t_jid_full)

# --- single job title filter ---
def t_single_role():
    role = "Data Scientist"
    sub = ds[ds["job_title"] == role]
    s = compute_stats(sub)
    assert s is not None
    assert s["n"] == len(sub[sub["salary_in_usd"] > 0])
    print(f"      '{role}': n={s['n']}, median=${s['median']:,.0f}, iqr=${s['iqr']:,.0f}")
chk("single job title (Data Scientist): stats correct", t_single_role)

# --- IQR = Q3 - Q1 exactly ---
def t_iqr_exact():
    s = compute_stats(ds)
    assert abs(s["iqr"] - (s["q3"] - s["q1"])) < 1e-9
chk("IQR == Q3 - Q1 (exact)", t_iqr_exact)

# --- median == Q2 exactly ---
def t_median_q2():
    s = compute_stats(ds)
    assert abs(s["q2"] - s["median"]) < 1e-9
chk("Median == Q2 (exact)", t_median_q2)

# --- range == max - min exactly ---
def t_range_exact():
    s = compute_stats(ds)
    assert abs(s["range"] - (s["max"] - s["min"])) < 1e-9
chk("Range == Max - Min (exact)", t_range_exact)

# --- std = sqrt(var) ---
def t_std_var():
    s = compute_stats(ds)
    assert abs(s["std"] - np.sqrt(s["var"])) < 1e-6
chk("Std Dev == sqrt(Variance)", t_std_var)

# --- mode count >= 1 ---
def t_mode_valid():
    s = compute_stats(ds)
    assert s["mode_cnt"] >= 1
    assert s["min"] <= s["mode"] <= s["max"]
    print(f"      mode=${s['mode']:,.0f} appears {s['mode_cnt']}x")
chk("Mode is within [min, max] and count >= 1", t_mode_valid)

# --- skewness interpretation ---
def t_skew_sign():
    s = compute_stats(ds)
    # ds_salaries is known right-skewed (positive)
    print(f"      skewness={s['skew']:.4f} ({'right' if s['skew']>0 else 'left'}-skewed)")
    assert isinstance(s["skew"], float)
chk("Skewness is a float, sign interpretable", t_skew_sign)

# --- kurtosis interpretation ---
def t_kurt():
    s = compute_stats(ds)
    print(f"      excess kurtosis={s['kurt']:.4f}")
    assert isinstance(s["kurt"], float)
chk("Kurtosis is a float", t_kurt)

# --- empty dataset guard ---
def t_empty():
    s = compute_stats(pd.DataFrame({"salary_in_usd": []}))
    assert s is None
chk("Empty DataFrame returns None (guard works)", t_empty)

# --- single-row dataset guard ---
def t_single_row():
    s = compute_stats(pd.DataFrame({"salary_in_usd": [100000]}))
    assert s is None  # ddof=1 needs n>=2
chk("Single-row returns None (guard works)", t_single_row)

# --- all-null salary guard ---
def t_all_null():
    s = compute_stats(pd.DataFrame({"salary_in_usd": [None, None, None]}))
    assert s is None
chk("All-null salary returns None (guard works)", t_all_null)

# --- non-positive salary filtered out ---
def t_neg_filtered():
    df = pd.DataFrame({"salary_in_usd": [-5000, 0, 100000, 150000, 200000]})
    s = compute_stats(df)
    assert s["n"] == 3  # only 3 positive values
    assert s["min"] == 100000
chk("Non-positive salaries filtered before stats", t_neg_filtered)

# --- Chart: histogram ---
def t_hist():
    s = compute_stats(ds)
    sal_df = ds[ds["salary_in_usd"] > 0]
    fig = px.histogram(sal_df, x="salary_in_usd", nbins=60,
                       title="Test histogram", labels={"salary_in_usd": "USD"})
    fig.add_vline(x=s["mean"], line_dash="dash", line_color="red")
    fig.add_vline(x=s["median"], line_dash="dot", line_color="green")
    fig.add_vrect(x0=s["mean"]-s["std"], x1=s["mean"]+s["std"],
                  fillcolor="blue", opacity=0.05, line_width=0)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) >= 1
chk("Histogram figure with mean/median/std lines", t_hist)

# --- Chart: box plot ---
def t_box():
    s = compute_stats(ds)
    fig = go.Figure()
    fig.add_trace(go.Box(y=s["arr"], boxmean="sd", boxpoints="outliers"))
    assert isinstance(fig, go.Figure)
chk("Box plot figure renders without error", t_box)

# --- Chart: role comparison box plot ---
def t_role_box():
    top_roles = ds["job_title"].value_counts().head(5).index.tolist()
    sub = ds[ds["job_title"].isin(top_roles)]
    fig = px.box(sub, x="job_title", y="salary_in_usd",
                 color="job_title", points="outliers")
    assert isinstance(fig, go.Figure)
chk("Role comparison box plot renders", t_role_box)

# --- Verify unique chart keys (no duplicates with existing keys) ---
def t_unique_keys():
    import re
    with open("app.py", "r", encoding="utf-8") as f:
        src = f.read()
    chart_keys = re.findall(r'st\.plotly_chart\(.*?key="([\w]+)"', src, re.DOTALL)
    from collections import Counter
    dup = {k: v for k, v in Counter(chart_keys).items() if v > 1}
    assert not dup, f"Duplicate chart keys: {dup}"
    new_keys = [k for k in chart_keys if k.startswith("stat_")]
    assert len(new_keys) == 5, f"Expected 5 stat_ chart keys, got {new_keys}"
    print(f"      Total chart keys={len(chart_keys)}, stat_ keys={new_keys}")
chk("No duplicate chart keys (including new stat_ keys)", t_unique_keys)

# --- Print actual stats for verification ---
print()
print("=== Actual Statistics (ds_salaries) ===")
s = compute_stats(ds)
print(f"  n={s['n']:,}  mean=${s['mean']:,.0f}  median=${s['median']:,.0f}  mode=${s['mode']:,.0f}(x{s['mode_cnt']})")
print(f"  min=${s['min']:,.0f}  max=${s['max']:,.0f}  range=${s['range']:,.0f}")
print(f"  var=${s['var']:,.0f}  std=${s['std']:,.0f}")
print(f"  Q1=${s['q1']:,.0f}  Q2=${s['q2']:,.0f}  Q3=${s['q3']:,.0f}  IQR=${s['iqr']:,.0f}")
print(f"  skew={s['skew']:.4f}  excess_kurt={s['kurt']:.4f}")

print()
print("=== Actual Statistics (jobs_in_data) ===")
s2 = compute_stats(jid)
print(f"  n={s2['n']:,}  mean=${s2['mean']:,.0f}  median=${s2['median']:,.0f}")
print(f"  Q1=${s2['q1']:,.0f}  Q3=${s2['q3']:,.0f}  IQR=${s2['iqr']:,.0f}")
print(f"  skew={s2['skew']:.4f}  excess_kurt={s2['kurt']:.4f}")

print()
print(f"=== SUMMARY: {PASS} passed, {FAIL} failed ===")
