import pandas as pd
from pathlib import Path

# ============================================================
# CONFIG PATHS
# ============================================================
hist_file = r"F:\Ambikesh\My_projects\Mini project 2025\bihar2025_vote_analysis\data\processed\merged\merged_master_model1_v3_20251111_020606.csv"
cand_file = r"F:\Ambikesh\My_projects\Mini project 2025\bihar2025_vote_analysis\data\processed\preprocesed\mahua_vaishali_bihar2025_candidates_cleaned.xlsx"
out_file = r"F:\Ambikesh\My_projects\Mini project 2025\bihar2025_vote_analysis\data\processed\merged\merged_2025_features.csv"

# ============================================================
# LOAD FILES
# ============================================================
hist = pd.read_csv(hist_file)
cand = pd.read_excel(cand_file)

# ------------------------------------------------------------
# Filter latest (2020) constituency-level base
# ------------------------------------------------------------
latest = hist[hist["year"] == 2020].copy()

# Drop only *vote-related* columns, not feature columns
drop_cols = [
    "votes_general", "votes_postal", "votes_total",
    "vote_share_percent", "rank", "winner_flag"
]
latest = latest.drop(columns=[c for c in drop_cols if c in latest.columns])

# ------------------------------------------------------------
# Keep all other columns safely (no mean over full df)
# ------------------------------------------------------------
# We only average *numeric indicators* like literacy_rate_, bpl_, etc.
# Keep one representative row for Mahua-Vaishali
group_keys = ["district", "constituency"]
numeric_cols = latest.select_dtypes(include=["number"]).columns
agg_dict = {col: "mean" for col in numeric_cols if col not in group_keys}
for key in group_keys:
    agg_dict[key] = "first"

latest = latest.groupby(group_keys, as_index=False).agg(agg_dict)

# ------------------------------------------------------------
# Prepare candidate data (rename + clean)
# ------------------------------------------------------------
cand = cand.rename(columns={
    "candidate": "candidate_name",
    "Candidate": "candidate_name"
})
cand.columns = cand.columns.str.strip()

# Add constant columns for merging compatibility
latest["year"] = 2025
latest["state"] = "Bihar"

# ------------------------------------------------------------
# Merge candidates into base constituency structure
# ------------------------------------------------------------
# This will duplicate base socioeconomic + historical info for each candidate
merged_2025 = pd.merge(latest, cand, how="cross")

# ------------------------------------------------------------
# Fill in missing but required model columns
# ------------------------------------------------------------
# Some features exist in 2020 model training but not in candidate file
required_cols = [
    "alliance", "alliance_encoded", "dominant_caste_share",
    "margin_percent", "effective_caste_support", "anti_alliance"
]
for col in required_cols:
    if col not in merged_2025.columns:
        merged_2025[col] = 0

# Fix basic identifiers
merged_2025["district"] = "Vaishali"
merged_2025["constituency"] = "Mahua"
merged_2025["state"] = "Bihar"

# ------------------------------------------------------------
# Clean + reorder columns for consistency
# ------------------------------------------------------------
merged_2025 = merged_2025.fillna(0)
ordered_cols = [c for c in hist.columns if c in merged_2025.columns] + \
               [c for c in merged_2025.columns if c not in hist.columns]
merged_2025 = merged_2025[ordered_cols]

# ============================================================
# SAVE FINAL OUTPUT
# ============================================================
Path(out_file).parent.mkdir(parents=True, exist_ok=True)
merged_2025.to_csv(out_file, index=False)

print(f"✅ 2025 prediction dataset saved successfully at:\n{out_file}")
print("📊 Final Shape:", merged_2025.shape)
print("\n🔍 Preview (first 10 rows):")
print(merged_2025.head(10)[
    ["district", "constituency", "year", "candidate_name", "party",
     "alliance", "dominant_caste_share", "margin_percent"]
])
