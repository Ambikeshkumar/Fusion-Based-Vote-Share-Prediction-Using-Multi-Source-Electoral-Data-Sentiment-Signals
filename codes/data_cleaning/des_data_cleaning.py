import pandas as pd
import os
import re

# === INPUT AND OUTPUT PATHS ===
input_path = r"F:\Ambikesh\My_projects\Mini project 2025\bihar2025_vote_analysis\data\cleaned\Des\Mahua_Economic_2010_2023_detailed_updated.xlsx"
output_folder = r"F:\Ambikesh\My_projects\Mini project 2025\bihar2025_vote_analysis\data\processed\preprocesed"
output_file = os.path.join(output_folder, "mahua_economic_2010_2023_cleaned.xlsx")

# === STEP 1: READ RAW EXCEL FILE ===
raw_df = pd.read_excel(input_path, header=None)

# === STEP 2: AUTO-DETECT HEADER ROW ===
header_row = None
for i in range(len(raw_df)):
    row = raw_df.iloc[i].astype(str).tolist()
    # detect header keywords like 'year', 'income', 'gdp', 'sector'
    if any(re.search(r'\byear\b|\bgdp\b|\bincome\b|\bsector\b|\bpopulation\b', str(x).lower()) for x in row):
        header_row = i
        break

if header_row is None:
    header_row = 0  # fallback if not found

# re-read using detected header
df = pd.read_excel(input_path, header=header_row)

# === STEP 3: STANDARDIZE COLUMN NAMES ===
df.columns = (
    df.columns
    .astype(str)
    .str.strip()
    .str.lower()
    .str.replace(' ', '_')
    .str.replace('[^a-z0-9_]', '', regex=True)
)

# === STEP 4: REMOVE EMPTY ROWS & DUPLICATES ===
df = df.dropna(how='all')
df = df.drop_duplicates()

# === STEP 5: CLEAN TEXT COLUMNS ===
for col in df.select_dtypes(include='object').columns:
    df[col] = (
        df[col]
        .astype(str)
        .str.replace(r'[^\w\s.%()-]', '', regex=True)  # remove symbols
        .str.strip()
    )

# === STEP 6: CONVERT NUMERIC COLUMNS WHERE POSSIBLE ===
for col in df.columns:
    try:
        df[col] = pd.to_numeric(df[col], errors='ignore')
    except Exception:
        pass

# === STEP 7: RESET INDEX ===
df.reset_index(drop=True, inplace=True)

# === STEP 8: SAVE CLEANED DATA ===
os.makedirs(output_folder, exist_ok=True)
df.to_excel(output_file, index=False)

# === STEP 9: VALIDATION SUMMARY ===
print("✅ DES Economic data cleaning complete!")
print("Cleaned file saved to: " + output_file)
print("\n--- Validation Summary ---")
print("Rows:", len(df))
print("Columns:", len(df.columns))
print("\nMissing values per column:")
print(df.isna().sum())
print("\nSample cleaned data:")
print(df.head(10))
