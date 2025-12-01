import pandas as pd
import os

# ========= INPUT FILES =========
files = {
    "2010": r"F:\Ambikesh\My_projects\Mini project 2025\bihar2025_vote_analysis\data\cleaned\eci\2010.xlsx",
    "2015": r"F:\Ambikesh\My_projects\Mini project 2025\bihar2025_vote_analysis\data\cleaned\eci\2015.xlsx",
    "2020": r"F:\Ambikesh\My_projects\Mini project 2025\bihar2025_vote_analysis\data\cleaned\eci\2020.xlsx"
}

# ========= OUTPUT PATH =========
output_path = r"F:\Ambikesh\My_projects\Mini project 2025\bihar2025_vote_analysis\data\processed\preprocesed"
os.makedirs(output_path, exist_ok=True)
output_file = os.path.join(output_path, "eci_cleaned_bihar_2010_2020_with_summary.xlsx")

cleaned_dfs = []

# ========= CLEANING & STANDARDIZATION =========
# ========= CLEANING & STANDARDIZATION =========
for year, path in files.items():
    print("📄 Loading " + str(year) + " file from: " + path)
    df = pd.read_excel(path, skiprows=2)

    df.columns = [
        "state", "ac_no", "ac_name", "candidate_name", "sex", "age", "category",
        "party", "votes_general", "votes_postal", "votes_total", "turnout_percent"
    ]

    df["year"] = int(year)

    # --- Drop TOTAL rows (like TOTAL : NAN ...) ---
    df = df[~df["state"].astype(str).str.startswith("TOTAL")]

    # --- Add new column before candidate_name ---
    df.insert(df.columns.get_loc("candidate_name"), "candidate_year", df["year"])

    # --- Clean candidate names (keep logic same) ---
    df["candidate_name"] = (
        df["candidate_name"]
        .astype(str)
        .str.replace(r"^\d+\s+", "", regex=True)
        .str.strip()
        .str.upper()
    )

    # --- Convert numeric fields ---
    for col in ["votes_general", "votes_postal", "votes_total", "turnout_percent"]:
        df[col] = (
            df[col]
            .astype(str)
            .str.replace(",", "", regex=False)
            .str.extract(r"(\d+\.?\d*)")[0]
            .astype(float)
        )

    cleaned_dfs.append(df)

# ========= MERGE ALL YEARS =========
eci = pd.concat(cleaned_dfs, ignore_index=True)

# ========= DERIVED METRICS =========
eci["votes_total"] = eci["votes_total"].fillna(0)

# Vote share within each constituency-year
eci["vote_share_percent"] = (
    eci.groupby(["year", "ac_no"])["votes_total"]
    .transform(lambda x: x / x.sum() * 100)
)

# Rank and identify winners
eci["rank"] = eci.groupby(["year", "ac_no"])["votes_total"].rank(
    ascending=False, method="first"
)
eci["winner_flag"] = (eci["rank"] == 1).astype(int)

# --- Margin calculation ---
def calc_margin(group):
    top = group.nlargest(2)
    if len(top) < 2:
        return 0.0
    return float(top.iloc[0] - top.iloc[1])

margin_df = (
    eci.groupby(["year", "ac_no"])["votes_total"]
    .apply(calc_margin)
    .reset_index(name="margin_votes")
)
eci = eci.merge(margin_df, on=["year", "ac_no"], how="left")

eci["margin_percent"] = 0.0
group_totals = eci.groupby(["year", "ac_no"])["votes_total"].transform("sum")
eci.loc[group_totals > 0, "margin_percent"] = (
    eci.loc[group_totals > 0, "margin_votes"] / group_totals[group_totals > 0] * 100
)


# ========= MERGE ALL YEARS =========
eci = pd.concat(cleaned_dfs, ignore_index=True)

# ========= DERIVED METRICS =========
eci["votes_total"] = eci["votes_total"].fillna(0)

# Vote share within each constituency-year
eci["vote_share_percent"] = (
    eci.groupby(["year", "ac_no"])["votes_total"]
    .transform(lambda x: x / x.sum() * 100)
)

# Rank and identify winners
eci["rank"] = eci.groupby(["year", "ac_no"])["votes_total"].rank(
    ascending=False, method="first"
)
eci["winner_flag"] = (eci["rank"] == 1).astype(int)

# --- Robust margin calculation ---
def calc_margin(group):
    top = group.nlargest(2)
    if len(top) < 2:
        return 0.0  # if only one candidate, margin = 0
    return float(top.iloc[0] - top.iloc[1])

# Calculate margin per constituency-year
margin_df = (
    eci.groupby(["year", "ac_no"])["votes_total"]
    .apply(calc_margin)
    .reset_index(name="margin_votes")
)

# Merge margin data
eci = eci.merge(margin_df, on=["year", "ac_no"], how="left")

# Compute margin percent safely
eci["margin_percent"] = 0.0
group_totals = eci.groupby(["year", "ac_no"])["votes_total"].transform("sum")
eci.loc[group_totals > 0, "margin_percent"] = (
    eci.loc[group_totals > 0, "margin_votes"] / group_totals[group_totals > 0] * 100
)

# ========= SUMMARY TABLES =========
# 1️⃣ Party summary
party_summary = (
    eci.groupby(["year", "party"])
    .agg(
        total_votes=("votes_total", "sum"),
        avg_vote_share=("vote_share_percent", "mean"),
        seats_won=("winner_flag", "sum")
    )
    .reset_index()
    .sort_values(["year", "total_votes"], ascending=[True, False])
)

# 2️⃣ Constituency winners summary
constituency_summary = (
    eci[eci["winner_flag"] == 1]
    .loc[:, ["year", "ac_no", "ac_name", "candidate_name", "party",
             "votes_total", "margin_votes", "margin_percent"]]
    .sort_values(["year", "ac_no"])
)

# ========= EXPORT TO EXCEL =========
with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
    eci.to_excel(writer, sheet_name="cleaned_data", index=False)
    party_summary.to_excel(writer, sheet_name="party_summary", index=False)
    constituency_summary.to_excel(writer, sheet_name="constituency_summary", index=False)

print("✅ ECI Cleaning + Merging + Summary Completed Successfully!")
print("📁 Output saved to:")
print(output_file)
print("🧾 Sheets created: cleaned_data, party_summary, constituency_summary")


