# predict_2025_hybrid_with_rule_fusion_v3.py
"""
2025 prediction script — hybrid ML + rule fusion
Mode = Medium Fusion (75% ML + 25% Rule)
"""

import os
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

# ---------------- CONFIG ----------------
DATA_2025 = Path(
    r"E:\Ambikesh\My_projects\Mini project 2025\bihar2025_vote_analysis\data\processed\merged\merged_2025_features.csv"
)
MODELS_DIR = Path(
    r"E:\Ambikesh\My_projects\Mini project 2025\bihar2025_vote_analysis\models"
)
MODEL_FILE = MODELS_DIR / "mahua_turnout_boosted_hybrid_v19_rule_fixed_votes.joblib"

OUT_DIR = MODELS_DIR / "predictions_2025"
OUT_DIR.mkdir(parents=True, exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_FILE = OUT_DIR / f"bihar2025_predictions_rule_fusion_medium_{timestamp}.csv"

DEFAULT_TOTAL_VOTES = 210000

# Fusion weight (Mode 2)
ML_WEIGHT = 0.75
RULE_WEIGHT = 0.25
# ---------------- LOAD MODEL ----------------
if not MODEL_FILE.exists():
    raise FileNotFoundError(f"Model file not found: {MODEL_FILE}")

print("🔹 Loading hybrid ML model bundle...")
bundle = joblib.load(MODEL_FILE)

gb_pipe = bundle["gb"]
rf_pipe = bundle["rf"]
meta_ridge = bundle["meta"]
model_features = bundle["features"]

print("✅ Model loaded successfully.\n")

# ---------------- LOAD DATA ----------------
df_raw = pd.read_csv(DATA_2025)
print(f"📥 Loaded 2025 dataset: {df_raw.shape}")

meta_cols = ["district", "constituency", "candidate_name", "party"]
for c in ["candidate_name", "party"]:
    if c not in df_raw.columns:
        df_raw[c] = "UNKNOWN"

meta_df = df_raw[meta_cols].copy().reset_index(drop=True)
df = df_raw.copy()

# ---------------- NORMALISE KEY FIELDS ----------------
def clean_numeric(s):
    s = pd.to_numeric(s, errors="coerce")
    if s.max() <= 1:
        s = s * 100
    return s.fillna(s.median())

for col in ["turnout_percent", "literacy_rate_", "bpl_", "effective_caste_support", "dominant_caste_share"]:
    if col in df.columns:
        df[col] = clean_numeric(df[col])

for col in ["loyalty_factor", "anti_alliance_score", "alliance_encoded"]:
    if col in df.columns:
        arr = pd.to_numeric(df[col], errors="coerce")
        if arr.max() > 1.5:
            arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-9)
        df[col] = arr.fillna(arr.median())

# ---------------- INTERACTION FEATURES ----------------
if "turnout_percent" not in df.columns:
    df["turnout_percent"] = 60.0

for col in ["loyalty_factor", "anti_alliance_score", "effective_caste_support", "alliance_encoded"]:
    if col not in df.columns:
        df[col] = 0.5 + np.random.normal(0, 0.05, len(df))

df["turnout_loyalty"] = df["turnout_percent"] * df["loyalty_factor"]
df["turnout_anti_alliance"] = df["turnout_percent"] * (1 - df["anti_alliance_score"])
df["turnout_caste_support"] = df["turnout_percent"] * df["effective_caste_support"]
df["turnout_alliance"] = df["turnout_percent"] * df["alliance_encoded"]

m = df["turnout_percent"].replace(0, np.nan).mean()
df["turnout_weight"] = df["turnout_percent"] / (m if not np.isnan(m) else 60.0)

# ---------------- ALIGN WITH TRAINING FEATURES ----------------
percent_cols = [
    "turnout_percent", "effective_caste_support", "anti_alliance_score",
    "loyalty_factor", "dominant_caste_share", "bpl_", "literacy_rate_"
]

for col in percent_cols:
    if col in df.columns and df[col].max() > 1:
        df[col] = df[col] / 100.0

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
df[numeric_cols] = df[numeric_cols].apply(lambda x: x.fillna(x.median()))

missing = [f for f in model_features if f not in df.columns]

if missing:
    med = df.select_dtypes(include=[np.number]).median().mean()
    for m in missing:
        df[m] = med + np.random.normal(0, 0.02, len(df))
        df[m] = np.clip(df[m], 0, 1)

for f in model_features:
    if f not in df.columns:
        df[f] = df[model_features].median().mean()

X = df.reindex(columns=model_features)

# micro variance fix
flat_cols = X.var()[X.var() < 1e-9].index.tolist()
for c in flat_cols:
    X[c] += np.random.normal(0, 1e-4, len(X))

X = X.fillna(X.median())

print("✅ Feature matrix aligned.\n")

# ---------------- ML PREDICTION ----------------
print("🔸 Running ML predictions...")

gb_preds = gb_pipe.predict(X)
rf_preds = rf_pipe.predict(X)

stack = np.vstack([gb_preds, rf_preds]).T
ml_pred = np.clip(meta_ridge.predict(stack), 0, 100)

# ---------------- RULE-BASED SCORE ----------------
print("🔸 Computing rule-based vote strength...")

rule_df = df.copy()

if "candidate_assets_log" not in rule_df.columns:
    if "candidate_assets" in rule_df.columns:
        rule_df["candidate_assets_log"] = np.log1p(pd.to_numeric(rule_df["candidate_assets"], errors="coerce").fillna(0))
    else:
        med = rule_df.select_dtypes(include=[np.number]).median().mean()
        rule_df["candidate_assets_log"] = np.log1p(np.abs(med))

rule_raw = (
      4 * rule_df["alliance_encoded"]
    + 35 * rule_df["effective_caste_support"]
    - 10 * rule_df["anti_alliance_score"]
    + 15 * rule_df["loyalty_factor"]
    + 10 * rule_df["turnout_percent"]
    + 5 * rule_df["candidate_assets_log"]
)

rmin, rmax = rule_raw.min(), rule_raw.max()
rule_norm = (rule_raw - rmin) / (rmax - rmin + 1e-9) * 100

# ---------------- FUSION (Medium 50/50) ----------------
print("🔸 Applying ML + Rule Fusion (Medium 50/50)...")

final_pred = (ML_WEIGHT * ml_pred) + (RULE_WEIGHT * rule_norm)
final_pred = np.clip(final_pred, 0, 100)

# ---------------- BUILD OUTPUT ----------------
pred_df = meta_df.copy()
pred_df["ml_pred_vote_share"] = ml_pred
pred_df["rule_pred_vote_share"] = rule_norm
pred_df["pred_vote_share"] = final_pred

REGISTERED_VOTERS_TOTAL = DEFAULT_TOTAL_VOTES / 0.60
TOTAL_ACTUAL_VOTES = REGISTERED_VOTERS_TOTAL * 0.60

pred_df["predicted_votes"] = (pred_df["pred_vote_share"] / 100) * TOTAL_ACTUAL_VOTES

pred_df["predicted_rank"] = pred_df.groupby("constituency")["pred_vote_share"].rank(
    ascending=False, method="dense"
)
pred_df["predicted_winner"] = (pred_df["predicted_rank"] == 1).astype(int)

pred_df = pred_df.drop_duplicates()

cols_out = [
    "district", "constituency", "candidate_name", "party",
    "ml_pred_vote_share", "rule_pred_vote_share", "pred_vote_share",
    "predicted_votes", "predicted_rank", "predicted_winner"
]

pred_df[cols_out].sort_values(["constituency", "predicted_rank"]).to_csv(OUT_FILE, index=False)

print("\n" + "=" * 80)
print(f"✅ 2025 PREDICTION SUMMARY ({len(pred_df)} candidates)")
print("=" * 80)
print(f"📊 Vote share range: {pred_df['pred_vote_share'].min():.2f}% – {pred_df['pred_vote_share'].max():.2f}%")
print(f"📈 Mean predicted vote share: {pred_df['pred_vote_share'].mean():.2f}%\n")

# ---------------- CLEAN SUMMARY OUTPUT (Final Fusion Only) ----------------

print("\n" + "=" * 80)
print(f"✅ 2025 PREDICTION SUMMARY ({len(pred_df)} candidates)")
print("=" * 80)

print(f"📊 Vote share range: {pred_df['pred_vote_share'].min():.2f}% – {pred_df['pred_vote_share'].max():.2f}%")
print(f"📈 Mean predicted vote share: {pred_df['pred_vote_share'].mean():.2f}%\n")

# ---------------- TOP 10 ----------------
print("🏆 Top 10 Predicted Candidates:")
print(
    pred_df.sort_values("pred_vote_share", ascending=False)
    .head(10)[[
        "district",
        "constituency",
        "candidate_name",
        "party",
        "pred_vote_share",
        "predicted_votes",
        "predicted_rank",
        "predicted_winner"
    ]]
    .round(6)
    .to_string(index=False)
)

# ---------------- TOP 3 BY CONSTITUENCY ----------------
print("\n🗳️ Constituency Top 3 Summary:\n")
for const, g in pred_df.groupby("constituency"):
    print("-" * 80)
    dist = g["district"].iloc[0]
    print(f"📍 {const.upper()} — {dist}")
    print(
        g.sort_values("pred_vote_share", ascending=False)
        .head(3)[[
            "candidate_name",
            "party",
            "pred_vote_share",
            "predicted_rank"
        ]]
        .round(6)
        .to_string(index=False)
    )
print("-" * 80)

# ---------------- WINNERS ----------------
winners = pred_df[pred_df["predicted_winner"] == 1]
print(f"\n🏁 Predicted Winners ({len(winners)} total):")
print(
    winners[[
        "district",
        "constituency",
        "candidate_name",
        "party",
        "pred_vote_share",
        "predicted_votes"
    ]]
    .round(6)
    .to_string(index=False)
)

print("\n" + "=" * 80)
print(f"📂 Results saved → {OUT_FILE}")
print("=" * 80)


