import pandas as pd
import numpy as np

# ── 1. LOAD DATASET ───────────────────────────────────────────────────────────
df = pd.read_csv('Testing_carlease')   # <-- same CSV as the clustering script

# ── 2. RENAME COLUMNS (must match k_medoids_clustering.py exactly) ────────────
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

# ── 3. SHUFFLE RANDOMLY ───────────────────────────────────────────────────────
df_random = df.sample(frac=1, random_state=42).reset_index(drop=True)

# ── 4. SAVE ───────────────────────────────────────────────────────────────────
df_random.to_csv('CT_random.csv', index=False)
print("Saved: CT_random.csv")
print(f"Total rows: {len(df_random)}")
print("\nFirst 10 rows:")
print(df_random[['requirement', 'risk_score', 'fault_found']].head(10))