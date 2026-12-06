"""Inspect the real IM-VACD data: folder layout, one file's shape and metadata."""
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path("data/real")
files = sorted(ROOT.rglob("*.csv"))
print("csv files:", len(files), "| total MB:", round(sum(f.stat().st_size for f in files) / 1e6))

print("\nfiles per folder:")
parents = Counter(str(f.parent.relative_to(ROOT)) for f in files)
for p, n in sorted(parents.items()):
    print(f"{n:4d}  {p}")

f = files[0]
df = pd.read_csv(f)
print("\nfile:", f.name, "| shape:", df.shape)
print("columns:", list(df.columns))
print("\nnon-null values per column:")
print(df.notna().sum().to_string())
meta_cols = [c for c in df.columns if c not in ("x", "y", "z", "acoustic")]
print("\nmetadata (first row):")
print(df.iloc[0][meta_cols].dropna().to_string())