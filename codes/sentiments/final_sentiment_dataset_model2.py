# prepare_final_sentiment_dataset_model2_nofstring.py
# Merge all sentiment Excel files → clean → normalize → encode → export model-ready dataset
# (No f-strings version)

import os
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

# ---------- CONFIG ----------
INPUT_FILES = [
    r"F:\Ambikesh\My_projects\Mini project 2025\bihar2025_vote_analysis\data\raw\sentiment_raw_2025\bihar_sentiment_master_simple.xlsx",
    r"F:\Ambikesh\My_projects\Mini project 2025\bihar2025_vote_analysis\data\raw\sentiment_raw_2025\bihar_sentiment_master.xlsx",
    r"F:\Ambikesh\My_projects\Mini project 2025\bihar2025_vote_analysis\data\raw\sentiment_raw_2025\mahua_sentiment_daily_1nov_9nov_final.xlsx",
    r"F:\Ambikesh\My_projects\Mini project 2025\bihar2025_vote_analysis\data\raw\sentiment_raw_2025\mahua_sentiment_daily_simple_1nov_9nov.xlsx"
]

OUTPUT_PATH = r"F:\Ambikesh\My_projects\Mini project 2025\bihar2025_vote_analysis\data\processed\final_sentiment_dataset_model2.xlsx"
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

# ---------- LOAD & MERGE ----------
dfs = []
for f in INPUT_FILES:
    if os.path.exists(f):
        try:
            df = pd.read_excel(f)
            print("✅ Loaded:", f, "(", df.shape[0], "rows )")
            dfs.append(df)
        except Exception as e:
            print("⚠️ Failed to load", f, "Error:", e)
    else:
        print("⚠️ Missing file:", f)

combined = pd.concat(dfs, ignore_index=True)
print("\n📊 Combined total rows before cleaning:", combined.shape[0])

# ---------- CLEANING ----------
combined.columns = [c.strip().replace(" ", "_").lower() for c in combined.columns]
if set(["date", "candidate", "party"]).issubset(combined.columns):
    combined.drop_duplicates(subset=["date", "candidate", "party"], keep="last", inplace=True)
combined = combined.dropna(how="all")

# Replace invalid numeric entries
for col in combined.columns:
    if "sentiment" in col or "count" in col:
        combined[col] = pd.to_numeric(combined[col], errors="coerce")

# Fill missing values
fill_defaults = {
    "youtube_sentiment": 0,
    "news_sentiment": 0,
    "reddit_sentiment": 0,
    "final_sentiment_score": 0,
    "youtube_count": 0,
    "news_count": 0
}
combined = combined.fillna(fill_defaults)

# ---------- ADD RUN TIMESTAMP ----------
combined["run_timestamp"] = pd.Timestamp.now()

# ---------- ENCODING ----------
if "candidate" in combined.columns:
    le_cand = LabelEncoder()
    combined["candidate_encoded"] = le_cand.fit_transform(combined["candidate"].astype(str))

if "party" in combined.columns:
    le_party = LabelEncoder()
    combined["party_encoded"] = le_party.fit_transform(combined["party"].astype(str))

if "constituency" in combined.columns:
    le_const = LabelEncoder()
    combined["constituency_encoded"] = le_const.fit_transform(combined["constituency"].astype(str))

# ---------- NORMALIZATION ----------
numeric_cols = [c for c in combined.columns if "sentiment" in c or "count" in c]
if len(numeric_cols) > 0:
    scaler = MinMaxScaler()
    combined[numeric_cols] = scaler.fit_transform(combined[numeric_cols])

# ---------- FEATURE SUMMARY ----------
print("\n🧾 Feature Summary:")
summary_cols = [c for c in numeric_cols if c in combined.columns]
if "candidate_encoded" in combined.columns:
    summary_cols.append("candidate_encoded")
if "party_encoded" in combined.columns:
    summary_cols.append("party_encoded")

print(combined[summary_cols].describe().round(3))

# ---------- SAVE ----------
combined.to_excel(OUTPUT_PATH, index=False)
print("\n✅ Model-ready sentiment dataset saved →", OUTPUT_PATH)
print("Final shape:", combined.shape)
