import pandas as pd

def calculate_apfd(csv_file, fault_column='fault_found'):
    df = pd.read_csv(csv_file)
    n = len(df)                          # total number of tests
    m = df[fault_column].sum()           # total number of fault-revealing tests

    if m == 0:
        print(f"{csv_file}: No faults found in dataset — APFD cannot be calculated.")
        return 0

    # Position (1-indexed) where each fault was first found
    fault_positions = df[df[fault_column] == 1].index + 1

    apfd = 1 - (fault_positions.sum() / (n * m)) + (1 / (2 * n))
    return round(float(apfd), 4)

# ── RUN FOR ALL FILES ─────────────────────────────────────────────────────────
files = [
    ('TT_prioritized_tests.csv',  'Treatment Team (K-Medoids Clustering)'),
    ('CT_random.csv',             'Control Team   (Random Priority)'),
]

print("=" * 55)
print("APFD RESULTS COMPARISON")
print("=" * 55)

results = {}
for fname, label in files:
    try:
        score = calculate_apfd(fname)
        results[label] = score
        bar = '█' * int(score * 30)
        print(f"{label}")
        print(f"  APFD = {score}  |  {bar}")
        print()
    except FileNotFoundError:
        print(f"File not found: {fname} — run the scripts first.\n")

# ── COMPARISON ────────────────────────────────────────────────────────────────
if len(results) == 2:
    scores = list(results.values())
    labels = list(results.keys())
    diff = round(scores[0] - scores[1], 4)
    print("=" * 55)
    if diff > 0:
        print(f"Treatment Team is BETTER by {diff} APFD points.")
        print("This supports ERQ 1 — clustering improves fault detection rate.")
    elif diff < 0:
        print(f"Control Team scored higher by {abs(diff)} APFD points.")
        print("Clustering did not outperform random in this run.")
    else:
        print("Both methods scored the same APFD.")
    print("=" * 55)