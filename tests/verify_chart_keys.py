import re, sys, collections

with open("app.py", "r", encoding="utf-8") as f:
    src = f.read()

# Count total st.plotly_chart calls
all_calls = re.findall(r"st\.plotly_chart\(", src)
total = len(all_calls)

# Extract all key= values specifically inside st.plotly_chart blocks
# Match key="something" anywhere in the file
all_keys = re.findall(r'key="([\w]+)"', src)
key_counts = collections.Counter(all_keys)

# Non-chart widget keys to exclude from chart duplicate check
widget_keys = {
    "jm_titles", "sal_titles", "sk_n", "exp_src",
    "sal_src", "gap_input", "job_search",
}

# Keys that appear in plotly_chart calls specifically
chart_keys = re.findall(r'st\.plotly_chart\(.*?key="([\w]+)"', src, re.DOTALL)

print(f"Total st.plotly_chart calls : {total}")
print(f"Calls with key=             : {len(chart_keys)}")
print(f"Calls without key=          : {total - len(chart_keys)}")
print()

dup = {k: v for k, v in collections.Counter(chart_keys).items() if v > 1}
if dup:
    print("DUPLICATE chart keys found:")
    for k, v in dup.items():
        print(f"  {k}: {v} times")
    sys.exit(1)
else:
    print("No duplicate chart keys -- OK")

print()
print("All chart keys assigned:")
for i, k in enumerate(chart_keys, 1):
    print(f"  {i:2}. {k}")
