import pandas as pd

# Path to your annotations
ANNOTATION_FILE = "preprocessed_data/master_annotations.csv"

print(f"Reading {ANNOTATION_FILE} to find all unique characters...")

try:
    df = pd.read_csv(ANNOTATION_FILE)
except FileNotFoundError:
    print(f"Error: Could not find {ANNOTATION_FILE}")
    print("Make sure you are in the correct directory.")
    exit()

# Get the 'text' column, convert to string, and find all unique characters
all_text = "".join(df['text'].astype(str).unique())
unique_chars = sorted(list(set(all_text)))

print("\n--- Unique Characters Found ---")
print(f"Total unique characters: {len(unique_chars)}")
print(unique_chars)

print("\n\n--- REQUIRED: Copy this list into dataset.py ---")
# Format it as a Python list for easy copy-paste
# We add the ' ' (space) at the beginning for the CTC blank token
formatted_list = "letters = [\n    ' ', " + ", ".join(f"'{c}'" for c in unique_chars if c != ' ') + "\n]"
print(formatted_list)