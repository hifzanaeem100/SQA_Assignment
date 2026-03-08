import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# ── 1. LOAD YOUR DATASET ──────────────────────────────────────────────────────
df = pd.read_csv('Testing_carlease.csv')   # <-- change this to your actual CSV filename

# ── 2. RENAME COLUMNS to standard names ──────────────────────────────────────
# Change the RIGHT side to match your actual column names exactly
df = df.rename(columns={
    'B_Req':      'requirement',
    'R_Priority': 'risk_score',
    'FP':         'component_id',
    'Complexity': 'complexity_raw',
    'Time':       'duration',
    'Cost':       'cost',
    'Priority':   'priority_raw'
})

# ── 3. CONVERT Complexity text → number ──────────────────────────────────────
complexity_map = {'Complex': 5, 'Medium': 3, 'Simple': 1}
df['complexity'] = df['complexity_raw'].map(complexity_map)
# If complexity is already a number, comment out the line above and use:
# df['complexity'] = df['complexity_raw']

# ── 4. CREATE fault_found column ─────────────────────────────────────────────
# Treat high priority test cases as fault-revealing (adjust threshold as needed)
priority_max = df['priority_raw'].max()
threshold = priority_max * 0.6   # top 40% = fault found
df['fault_found'] = (df['priority_raw'] >= threshold).astype(int)

print(f"Total rows: {len(df)}")
print(f"Fault-revealing tests: {df['fault_found'].sum()}")
print(f"Columns: {list(df.columns)}\n")

# ── 5. PREPARE FEATURES FOR CLUSTERING ───────────────────────────────────────
features = df[['risk_score', 'complexity', 'duration', 'cost']].fillna(0)
scaler = StandardScaler()
X = scaler.fit_transform(features)

# ── 6. K-MEDOIDS (implemented manually — no extra packages needed) ────────────
def k_medoids(X, k=5, max_iter=100, random_state=42):
    np.random.seed(random_state)
    n = len(X)

    # Pick k random starting medoids
    medoid_indices = np.random.choice(n, k, replace=False)

    for iteration in range(max_iter):
        # Assign each point to nearest medoid
        labels = []
        for i in range(n):
            distances = [np.linalg.norm(X[i] - X[m]) for m in medoid_indices]
            labels.append(np.argmin(distances))
        labels = np.array(labels)

        # Update medoids: for each cluster pick the point with min total distance
        new_medoids = []
        for cluster_id in range(k):
            cluster_points = np.where(labels == cluster_id)[0]
            if len(cluster_points) == 0:
                new_medoids.append(medoid_indices[cluster_id])
                continue
            # Calculate total distance from each point to all others in cluster
            min_dist = float('inf')
            best = cluster_points[0]
            for idx in cluster_points:
                total = sum(np.linalg.norm(X[idx] - X[j]) for j in cluster_points)
                if total < min_dist:
                    min_dist = total
                    best = idx
            new_medoids.append(best)

        new_medoids = np.array(new_medoids)

        # Stop if medoids didn't change
        if np.array_equal(sorted(new_medoids), sorted(medoid_indices)):
            print(f"K-Medoids converged after {iteration+1} iterations.")
            break
        medoid_indices = new_medoids

    return labels

# ── 7. RUN CLUSTERING ─────────────────────────────────────────────────────────
n_clusters = 5   # you can change this (try 3 to 7)
print(f"Running K-Medoids with {n_clusters} clusters on {len(df)} test cases...")
df['cluster'] = k_medoids(X, k=n_clusters)
print("Clustering done.\n")

# ── 8. GREEDY SORT within each cluster ───────────────────────────────────────
# Sort by: cluster first, then highest risk_score, then highest complexity
df_sorted = df.sort_values(
    by=['cluster', 'risk_score', 'complexity', 'duration'],
    ascending=[True, False, False, True]
).reset_index(drop=True)

# ── 9. SAVE OUTPUT ────────────────────────────────────────────────────────────
df_sorted.to_csv('TT_prioritized_tests.csv', index=False)
print("Saved: TT_prioritized_tests.csv")
print("\nFirst 10 rows of prioritized list:")
print(df_sorted[['requirement', 'risk_score', 'complexity', 'duration', 'fault_found', 'cluster']].head(10))