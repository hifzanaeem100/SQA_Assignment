import pandas as pd
import numpy as np

# ── 1. LOAD DATASET ───────────────────────────────────────────────────────────
df = pd.read_csv('dataset.csv')   # <-- same CSV as other scripts

# ── 2. RENAME COLUMNS ─────────────────────────────────────────────────────────
df = df.rename(columns={
    'B_Req':      'requirement',
    'R_Priority': 'risk_score',
    'FP':         'component_id',
    'Complexity': 'complexity_raw',
    'Time':       'duration',
    'Cost':       'cost',
    'Priority':   'priority_raw'
})

complexity_map = {'Complex': 5, 'Medium': 3, 'Simple': 1}
df['complexity'] = df['complexity_raw'].map(complexity_map)

priority_max = df['priority_raw'].max()
threshold = priority_max * 0.6
df['fault_found'] = (df['priority_raw'] >= threshold).astype(int)

# ── 3. FIREFLY ALGORITHM ──────────────────────────────────────────────────────
# How it works:
# Each test case is a "firefly". Fireflies with higher brightness (fitness score)
# attract others toward them. Over many iterations, all fireflies move toward
# the brightest ones — meaning the best test cases bubble to the top.
#
# Fitness = how valuable a test case is (high risk + high complexity + low time)

def fitness(row):
    # Higher risk and complexity = more valuable
    # Lower duration = cheaper to run early
    duration_safe = row['duration'] if row['duration'] > 0 else 1
    return (row['risk_score'] * 2 + row['complexity']) / duration_safe

def firefly_algorithm(df, n_fireflies=50, max_iter=30, alpha=0.2, beta=1.0, gamma=1.0, random_state=42):
    np.random.seed(random_state)
    n = len(df)

    # Each firefly is a random ordering of test case indices (a permutation)
    # We represent positions as fitness-weighted scores with small random noise
    scores = df.apply(fitness, axis=1).values.astype(float)

    # Normalize scores to 0-1
    scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)

    # Add random component (firefly position = score + noise)
    positions = scores.copy()

    print(f"Running Firefly Algorithm: {max_iter} iterations on {n} test cases...")

    for iteration in range(max_iter):
        for i in range(n):
            for j in range(n):
                if positions[j] > positions[i]:
                    # Firefly i is attracted to brighter firefly j
                    distance = abs(positions[i] - positions[j])
                    attractiveness = beta * np.exp(-gamma * distance ** 2)
                    # Move firefly i toward j, plus random walk
                    positions[i] += attractiveness * (positions[j] - positions[i])
                    positions[i] += alpha * (np.random.rand() - 0.5)
                    # Keep within bounds
                    positions[i] = np.clip(positions[i], 0, 1)

        if (iteration + 1) % 10 == 0:
            print(f"  Iteration {iteration + 1}/{max_iter} done.")

    return positions

# ── 4. RUN FIREFLY ────────────────────────────────────────────────────────────
final_scores = firefly_algorithm(df)
df['firefly_score'] = final_scores

# Sort by firefly score descending (highest score = run first)
df_sorted = df.sort_values('firefly_score', ascending=False).reset_index(drop=True)

# ── 5. SAVE ───────────────────────────────────────────────────────────────────
df_sorted.to_csv('CT_firefly.csv', index=False)
print("\nSaved: CT_firefly.csv")
print(f"Total rows: {len(df_sorted)}")
print("\nFirst 10 rows of Firefly-prioritized list:")
print(df_sorted[['requirement', 'risk_score', 'complexity', 'duration', 'fault_found', 'firefly_score']].head(10))