import os
import pandas as pd

# --- CONFIGURATION ---
# The folder containing your data
TARGET_FOLDER = "preprocessed_data" 

# The CSV files that need updating
# Add any other CSVs you have created (like train_annotations.csv)
CSV_FILES = [
    "annotations.csv", 
    "preprocessed_data/master_annotations.csv",
    "preprocessed_data/train_annotations.csv",
    "preprocessed_data/val_annotations.csv"
]

def rename_files_on_disk(root_dir):
    print(f"--- Scanning {root_dir} for '&' symbols ---")
    count = 0
    
    # We use topdown=False to rename files inside folders BEFORE renaming the folders themselves
    for root, dirs, files in os.walk(root_dir, topdown=False):
        
        # 1. Rename Files
        for filename in files:
            if '&' in filename:
                new_name = filename.replace('&', 'and')
                old_path = os.path.join(root, filename)
                new_path = os.path.join(root, new_name)
                
                try:
                    os.rename(old_path, new_path)
                    # print(f"Renamed file: {filename} -> {new_name}")
                    count += 1
                except OSError as e:
                    print(f"Error renaming {old_path}: {e}")

        # 2. Rename Directories
        for dirname in dirs:
            if '&' in dirname:
                new_name = dirname.replace('&', 'and')
                old_path = os.path.join(root, dirname)
                new_path = os.path.join(root, new_name)
                
                try:
                    os.rename(old_path, new_path)
                    print(f"Renamed folder: {dirname} -> {new_name}")
                    count += 1
                except OSError as e:
                    print(f"Error renaming {old_path}: {e}")
                    
    print(f"✅ Disk update complete. Renamed {count} items.")

def update_csv_references(csv_path):
    if not os.path.exists(csv_path):
        print(f"Skipping {csv_path} (File not found)")
        return

    print(f"--- Updating references in {csv_path} ---")
    try:
        df = pd.read_csv(csv_path)
        changes = 0
        
        # Check every text column for the & symbol
        for col in df.select_dtypes(include=['object']):
            if df[col].str.contains('&').any():
                # Replace & with and
                df[col] = df[col].str.replace('&', 'and', regex=False)
                changes += 1
        
        if changes > 0:
            df.to_csv(csv_path, index=False)
            print(f"✅ Updated {changes} columns in {csv_path}")
        else:
            print(f"No changes needed in {csv_path}")
            
    except Exception as e:
        print(f"Error updating CSV {csv_path}: {e}")

if __name__ == "__main__":
    # 1. Rename actual files/folders
    if os.path.exists(TARGET_FOLDER):
        rename_files_on_disk(TARGET_FOLDER)
    else:
        print(f"Warning: Folder '{TARGET_FOLDER}' not found.")

    # 2. Update the CSVs to match new names
    for csv in CSV_FILES:
        update_csv_references(csv)
        
    print("\n🎉 Done! You can now zip the folder for Kaggle.")