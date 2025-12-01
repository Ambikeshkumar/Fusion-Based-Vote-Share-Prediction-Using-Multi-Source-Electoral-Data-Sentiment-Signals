# train_hybrid_vote_share_mahua_v19_rule_boosted_fixed_votes.py
# -----------------------------------------------------------------------
# Training script with turnout interactions + custom rule + FIXED SCALING
# -----------------------------------------------------------------------

import os
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error
)
from sklearn.base import clone

# ----------------------------------------------------------
# CONFIG
# ----------------------------------------------------------
DATA_FILE = r"E:\Ambikesh\My_projects\Mini project 2025\bihar2025_vote_analysis\data\processed\merged\merged_master_model1_v3_20251111_020606.csv"
DATA_2025 = r"E:\Ambikesh\My_projects\Mini project 2025\bihar2025_vote_analysis\data\processed\merged\merged_2025_features.csv"
SAVE_DIR = Path(r"E:\Ambikesh\My_projects\Mini project 2025\bihar2025_vote_analysis\models")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------
# LOAD DATA
# ----------------------------------------------------------
df = pd.read_csv(DATA_FILE)
df_2025 = pd.read_csv(DATA_2025) if Path(DATA_2025).exists() else pd.DataFrame()

df = df.loc[df["constituency"].str.lower() == "mahua"].copy()
df = df.loc[df["year"].isin([2010, 2015, 2020])].copy()

TARGET = "vote_share_percent"

# ----------------------------------------------------------
# TURNOUT INTERACTIONS
# ----------------------------------------------------------
for col in ["turnout_percent", "loyalty_factor", "anti_alliance_score",
            "effective_caste_support", "alliance_encoded"]:
    if col not in df.columns:
        df[col] = 0.5

df["turnout_loyalty"] = df["turnout_percent"] * df["loyalty_factor"]
df["turnout_anti_alliance"] = df["turnout_percent"] * (1 - df["anti_alliance_score"])
df["turnout_caste_support"] = df["turnout_percent"] * df["effective_caste_support"]
df["turnout_alliance"] = df["turnout_percent"] * df["alliance_encoded"]

mean_turn = df["turnout_percent"].replace(0, np.nan).mean()
if pd.isna(mean_turn) or mean_turn == 0:
    mean_turn = 0.60
df["turnout_weight"] = df["turnout_percent"] / mean_turn

# ----------------------------------------------------------
# CUSTOM RULE-BASED FEATURE
# ----------------------------------------------------------
if "candidate_assets_log" not in df.columns:
    if "candidate_assets" in df.columns:
        df["candidate_assets_log"] = np.log1p(df["candidate_assets"])
    else:
        df["candidate_assets_log"] = np.log1p(df.select_dtypes(include=[np.number]).median(axis=1))

df["rule_vote_strength"] = (
      4  * df["alliance_encoded"]
    + 35 * df["effective_caste_support"]
    - 10 * df["anti_alliance_score"]
    + 15 * df["loyalty_factor"]
    + 10 * df["turnout_percent"]
    + 5  * df["candidate_assets_log"]
)

print("✅ Custom rule added → rule_vote_strength")

# ----------------------------------------------------------
# ALIGN FEATURES
# ----------------------------------------------------------
useful_2025_cols = [
    "alliance_encoded", "dominant_caste_share", "effective_caste_support",
    "anti_alliance_score", "loyalty_factor", "turnout_percent",
    "literacy_rate_", "bpl_", "median_income", "per_capita_income_rs",
    "agri_share_", "industry_share_", "services_share_",
    "mgnrega_participating_families_est", "estimated_schools_count",
    "estimated_hospitals_count"
]

interaction_cols = ["turnout_loyalty", "turnout_anti_alliance",
                    "turnout_caste_support", "turnout_alliance", "turnout_weight"]

features = useful_2025_cols + interaction_cols + ["candidate_assets_log", "rule_vote_strength"]

for c in features:
    if c not in df.columns:
        df[c] = df.select_dtypes(include=[np.number]).median(axis=1)

df[features] = df[features].apply(lambda col: col.fillna(col.median()), axis=0)

print(f"✅ Using {len(features)} features.")

# ----------------------------------------------------------
# TRAIN/TEST SPLIT (2010, 2015 → train | 2020 → test)
# ----------------------------------------------------------
train_df = df[df["year"].isin([2010, 2015])].copy()
test_df = df[df["year"] == 2020].copy()


X_train, y_train = train_df[features], train_df[TARGET]
X_test, y_test = test_df[features], test_df[TARGET]

sample_weights = train_df["turnout_weight"].fillna(1).values

# ----------------------------------------------------------
# MODELS
# ----------------------------------------------------------
def make_pipeline(est):
    return Pipeline([("scaler", StandardScaler()), ("model", est)])

gb_pipe = make_pipeline(
    GradientBoostingRegressor(n_estimators=300, max_depth=4,
                              learning_rate=0.05, random_state=42)
)

rf_pipe = make_pipeline(
    RandomForestRegressor(n_estimators=350, max_depth=9, random_state=42)
)

# ----------------------------------------------------------
# OOF + STACKING
# ----------------------------------------------------------
cv = KFold(n_splits=min(5, max(2, len(train_df))), shuffle=True, random_state=42)

oof = np.zeros((len(train_df), 2))
for i, pipe in enumerate([gb_pipe, rf_pipe]):
    preds = cross_val_predict(pipe, X_train, y_train, cv=cv, n_jobs=-1)
    oof[:, i] = preds
    print(f"✔ Base model {i+1} OOF done")

meta = RidgeCV(alphas=[0.1, 1.0, 10.0])
meta.fit(oof, y_train)

gb_full = clone(gb_pipe).fit(X_train, y_train, model__sample_weight=sample_weights)
rf_full = clone(rf_pipe).fit(X_train, y_train, model__sample_weight=sample_weights)

# ----------------------------------------------------------
# PREDICT 2020
# ----------------------------------------------------------
gb_preds = gb_full.predict(X_test)
rf_preds = rf_full.predict(X_test)

stack = np.vstack([gb_preds, rf_preds]).T
pred_real = np.clip(meta.predict(stack), 0, 100)

test_df["predicted_vote_share"] = pred_real
test_df["actual_vote_share"] = y_test.values

# ----------------------------------------------------------
# AGGREGATE BY CANDIDATE
# ----------------------------------------------------------
agg_df = (
    test_df.groupby(["candidate_name", "party"], as_index=False)
    .agg({
        "actual_vote_share": "mean",
        "predicted_vote_share": "mean"
    })
)

# ----------------------------------------------------------
# ✅ FIXED VOTE SCALING (NO NORMALIZATION BUG, NO DRIFT BUG)
# ----------------------------------------------------------
total_votes_cast = 172000

agg_df["actual_votes"] = (
    agg_df["actual_vote_share"] / 100 * total_votes_cast
).round().astype(int)

agg_df["predicted_votes"] = (
    agg_df["predicted_vote_share"] / 100 * total_votes_cast
).round().astype(int)

# No normalization
# No recalculation
# No drift dumping
# Pure correct scaling

# ----------------------------------------------------------
# METRICS
# ----------------------------------------------------------
rmse = np.sqrt(mean_squared_error(agg_df["actual_vote_share"], agg_df["predicted_vote_share"]))
mae = mean_absolute_error(agg_df["actual_vote_share"], agg_df["predicted_vote_share"])
r2 = r2_score(agg_df["actual_vote_share"], agg_df["predicted_vote_share"])

print("\n=== MAHUA 2020 EVALUATION ===")
print("RMSE:", rmse)
print("MAE:", mae)
print("R2:", r2)

print("\n--- PREDICTION TABLE ---")
print(agg_df.sort_values("actual_vote_share", ascending=False)[[
    "candidate_name", "party",
    "actual_vote_share", "predicted_vote_share",
    "actual_votes", "predicted_votes"
]])

winner = agg_df.loc[agg_df["predicted_vote_share"].idxmax()]
print(f"\n🏆 Predicted Winner → {winner['candidate_name']} ({winner['party']})")

# ----------------------------------------------------------
# SAVE MODEL
# ----------------------------------------------------------
model_save = SAVE_DIR / "mahua_turnout_boosted_hybrid_v19_rule_fixed_votes.joblib"
joblib.dump(
    {"gb": gb_full, "rf": rf_full, "meta": meta, "features": features},
    model_save
)

print("\n✅ Training complete. Model saved.")
