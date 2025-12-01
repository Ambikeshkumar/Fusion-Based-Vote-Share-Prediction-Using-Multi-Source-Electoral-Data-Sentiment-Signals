import pandas as pd
import os
import re

# === INPUT AND OUTPUT PATHS ===
input_path = r"F:\Ambikesh\My_projects\Mini project 2025\bihar2025_vote_analysis\data\cleaned\My neta\Mahua_Vaishali_Bihar2025_Candidates.xlsx"
output_folder = r"F:\Ambikesh\My_projects\Mini project 2025\bihar2025_vote_analysis\data\processed\preprocesed"
output_file = os.path.join(output_folder, "mahua_vaishali_bihar2025_candidates_cleaned.xlsx")

# === STEP 1: READ RAW EXCEL FILE ===
df = pd.read_excel(input_path)

# === STEP 2: STANDARDIZE COLUMN NAMES ===
df.columns = (
    df.columns
    .astype(str)
    .str.strip()
    .str.lower()
    .str.replace(' ', '_')
    .str.replace('[^a-z0-9_]', '', regex=True)
)

# === STEP 3: REMOVE EMPTY ROWS & DUPLICATES ===
df = df.dropna(how='all')
df = df.drop_duplicates()

# === STEP 4: CLEAN TEXT COLUMNS ===
for col in df.select_dtypes(include='object').columns:
    df[col] = (
        df[col]
        .astype(str)
        .str.replace(r'[^\w\s.%()-]', '', regex=True)  # remove special symbols
        .str.strip()
    )

# === STEP 5: CONVERT NUMERIC COLUMNS WHERE POSSIBLE ===
for col in df.columns:
    try:
        df[col] = pd.to_numeric(df[col], errors='ignore')
    except Exception:
        pass

# === STEP 6: RESET INDEX ===
df.reset_index(drop=True, inplace=True)

# === STEP 7: SAVE CLEANED DATA ===
os.makedirs(output_folder, exist_ok=True)
df.to_excel(output_file, index=False)

# === STEP 8: VALIDATION SUMMARY ===
print("✅ MyNeta candidate data cleaning complete!")
print("Cleaned file saved to: " + output_file)
print("\n--- Validation Summary ---")
print("Rows:", len(df))
print("Columns:", len(df.columns))
print("\nMissing values per column:")
print(df.isna().sum())
print("\nSample cleaned data:")
print(df.head(10))
