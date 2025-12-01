import pandas as pd
import os

# === INPUT AND OUTPUT PATHS ===
input_path = r"F:\Ambikesh\My_projects\Mini project 2025\bihar2025_vote_analysis\data\cleaned\Caste\mahua_caste_2010_2023.xlsx"
output_folder = r"F:\Ambikesh\My_projects\Mini project 2025\bihar2025_vote_analysis\data\processed\preprocesed"
output_file = os.path.join(output_folder, "mahua_caste_2010_2023_cleaned.xlsx")

# === STEP 1: READ EXCEL FILE ===
df = pd.read_excel(input_path)

# === STEP 2: STANDARDIZE COLUMN NAMES ===
df.columns = (
    df.columns
    .str.strip()               # remove spaces before/after
    .str.lower()               # lowercase
    .str.replace(' ', '_')     # replace spaces with underscores
    .str.replace('[^a-z0-9_]', '', regex=True)  # remove special chars
)

# === STEP 3: REMOVE EMPTY ROWS AND DUPLICATES ===
df = df.dropna(how='all')      # drop fully empty rows
df = df.drop_duplicates()      # drop duplicate rows

# === STEP 4: CLEAN TEXT COLUMNS ===
for col in df.select_dtypes(include='object').columns:
    df[col] = (
        df[col]
        .astype(str)
        .str.replace(r'[^\w\s.%()-]', '', regex=True)  # remove symbols
        .str.strip()
    )

# === STEP 5: RESET INDEX ===
df.reset_index(drop=True, inplace=True)

# === STEP 6: SAVE CLEANED DATA TO NEW FOLDER ===
# Create output folder if it doesn’t exist
os.makedirs(output_folder, exist_ok=True)

df.to_excel(output_file, index=False)

print("✅ Cleaning complete!")
print("Cleaned file saved to: " + output_file)

