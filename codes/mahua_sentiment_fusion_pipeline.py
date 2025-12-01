"""
mahua_sentiment_fusion_pipeline_v9_clean.py
-------------------------------------------
Clean + error-proof version
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

# ============================================================
# CONFIG
# ============================================================
BASE_PRED_PATH = r"F:\Ambikesh\My_projects\Mini project 2025\bihar2025_vote_analysis\models\predictions_2025\bihar2025_predictions_rule_fusion_medium_20251114_182848.csv"
SENTIMENT_PATH = r"F:\Ambikesh\My_projects\Mini project 2025\bihar2025_vote_analysis\data\processed\final_sentiment_dataset_model2.xlsx"
OUTPUT_PATH = r"F:\Ambikesh\My_projects\Mini project 2025\bihar2025_vote_analysis\mahua_predictions_2025__realworld.csv"

REGISTERED_VOTERS = 300000
LAST_TURNOUT = 0.7
BASE_TOTAL_VOTES = REGISTERED_VOTERS * LAST_TURNOUT
SENTIMENT_TURNOUT_ELASTICITY = 0.10

# ============================================================
# LOAD DATA
# ============================================================
print("📥 Loading datasets...")
base_df = pd.read_csv(BASE_PRED_PATH)
sent_df = pd.read_excel(SENTIMENT_PATH)

# ============================================================
# FIX COLUMN NAMES
# ============================================================
base_df.columns = base_df.columns.str.strip().str.lower()
sent_df.columns = sent_df.columns.str.strip().str.lower()

# unify candidate column
if "candidate_name" in base_df.columns:
    base_df = base_df.rename(columns={"candidate_name": "candidate"})
if "candidate" not in base_df.columns:
    raise ValueError("❌ Base prediction file has no candidate column.")

if "candidate_name" in sent_df.columns:
    sent_df = sent_df.rename(columns={"candidate_name": "candidate"})
if "candidate" not in sent_df.columns:
    raise ValueError("❌ Sentiment file has no candidate column.")

# ============================================================
# FILTER FOR MAHUA ONLY
# ============================================================
base = base_df[base_df["constituency"].str.lower() == "mahua"].copy()
sent = sent_df[sent_df["constituency"].str.lower() == "mahua"].copy()

if base.empty:
    raise ValueError("❌ Mahua not found in base prediction file.")
if sent.empty:
    raise ValueError("❌ Mahua not found in sentiment file.")

# ============================================================
# AGGREGATE SENTIMENT PER PARTY
# ============================================================
print("🧠 Aggregating sentiment per party...")

agg_cols = [c for c in ["final_sentiment_score", "youtube_sentiment", "news_sentiment", "youtube_count"] if c in sent.columns]
sent_summary = sent.groupby("party", as_index=False).agg({c: "mean" for c in agg_cols})

scaler = MinMaxScaler()

if "final_sentiment_score" in sent_summary.columns:
    sent_summary["sentiment_scaled"] = scaler.fit_transform(sent_summary[["final_sentiment_score"]])
else:
    cols = [c for c in ["youtube_sentiment", "news_sentiment"] if c in sent_summary.columns]
    sent_summary["sentiment_scaled"] = scaler.fit_transform(sent_summary[cols].mean(axis=1).values.reshape(-1, 1))

if "youtube_count" in sent_summary.columns:
    sent_summary["confidence"] = sent_summary["youtube_count"] / sent_summary["youtube_count"].max()
else:
    sent_summary["confidence"] = 1.0

sent_summary["sentiment_index"] = sent_summary["sentiment_scaled"] * sent_summary["confidence"]

# ============================================================
# MERGE PREDICTION + SENTIMENT
# ============================================================
print("⚙️ Merging and applying sentiment reweighting...")

merged = base.merge(sent_summary[["party", "sentiment_index"]], on="party", how="left")
merged["sentiment_index"] = merged["sentiment_index"].fillna(0)

mean_sent = merged["sentiment_index"].mean()
merged["sentiment_boost"] = 1 + (merged["sentiment_index"] - mean_sent)

merged["fused_vote_share_norm"] = merged["pred_vote_share"] * merged["sentiment_boost"]

base_mean = merged["pred_vote_share"].mean()
fused_mean = merged["fused_vote_share_norm"].mean()
scale_factor = base_mean / fused_mean
merged["fused_vote_share_norm"] *= scale_factor

# ============================================================
# TURNOUT ADJUSTMENT
# ============================================================
avg_sentiment = merged["sentiment_index"].mean()
turnout_factor = 1 + SENTIMENT_TURNOUT_ELASTICITY * (avg_sentiment - 0.5)
adjusted_total_votes = BASE_TOTAL_VOTES * turnout_factor

merged["predicted_votes"] = ((merged["fused_vote_share_norm"] / 100) * adjusted_total_votes).astype(int)

# ============================================================
# FINAL SORT + CLEAN OUTPUT
# ============================================================
merged = merged.sort_values("fused_vote_share_norm", ascending=False).reset_index(drop=True)
merged["rank"] = merged.index + 1
merged["vote_share"] = merged["fused_vote_share_norm"].round(2)

margin = merged.iloc[0]["vote_share"] - merged.iloc[1]["vote_share"]

# ============================================================
# PRINT CLEAN SUMMARY
# ============================================================
print("\n🎯 Mahua 2025 Final Prediction:")
final_cols = ["candidate", "party", "vote_share", "predicted_votes", "rank"]
print(merged[final_cols].to_string(index=False))

print(f"\n🏁 Winning Margin: {margin:.2f}%")
print(f"🗳️ Adjusted Total Votes: {adjusted_total_votes:,.0f}")
print(f"📂 Exported → {OUTPUT_PATH}")

# ============================================================
# EXPORT CLEAN FILE
# ============================================================
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
merged[final_cols].to_csv(OUTPUT_PATH, index=False)

# ============================================================
# PIE CHART (CLEAN LABELS)
# ============================================================
plt.figure(figsize=(9, 9))
colors = plt.cm.tab20.colors
sizes = merged["vote_share"].tolist()

labels = merged["candidate"] + " (" + merged["party"] + ")"
votes = merged["predicted_votes"].tolist()

wedges, _ = plt.pie(
    sizes,
    labels=labels,
    startangle=90,
    colors=colors,
    wedgeprops=dict(width=0.65, edgecolor='white')
)

for i, p in enumerate(wedges):
    ang = (p.theta2 - p.theta1) / 2. + p.theta1
    x, y = np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))
    plt.text(1.2 * x, 1.2 * y, f"{sizes[i]:.1f}%\n({votes[i]:,})", ha='center', fontsize=9)

plt.title("Mahua 2025 — Sentiment-Fused Vote Share", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.show()
