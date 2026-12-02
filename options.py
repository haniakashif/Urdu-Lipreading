# --- 1. GPU and Data Type ---
gpu = "0"
random_seed = 0
data_type = "coords" # This is used for the save_prefix

# --- 2. Paths (Mostly Ignored by our new dataset.py, but set for safety) ---
# Our new dataset.py is hard-coded to look for 'preprocessed_data',
# so these paths are just placeholders to prevent train.py from crashing.
video_path = "preprocessed_data/lip_images/"
train_list = "preprocessed_data/train_annotations.csv"
val_list = "preprocessed_data/val_annotations.csv"
anno_path = "preprocessed_data/"
coords_path = "preprocessed_data/lip_coordinates"

# --- 3. Padding (CRITICAL - Must match train.py) ---
# These are the fixed lengths your tensors will be padded to.
vid_padding = 75
txt_padding = 200

# --- 4. Training Parameters (CRITICAL - You must change these) ---
# Set batch_size based on your GPU VRAM. 40 is very high.
# Start with 8 or 16.
batch_size = 16 

base_lr = 2e-5
num_workers = 0 # MUST be 0 on Windows, or the loader will crash
max_epoch = 10000

# --- 5. Logging and Saving ---
display = 50
test_step = 1000
# Save your new fine-tuned model to a different folder
save_prefix = "weights/LipCoordNet_Urdu_finetuned" 

# --- 6. Pre-trained Model (CRITICAL - This is the fine-tuning part) ---
# This is the original model you are loading to fine-tune
weights = "weights/LipCoordNet_Urdu_finetuned_loss_2.188570976257324_wer_0.981042654028436_cer_1.1612425242608893.pt"

# --- 7. Other Settings (Leave as-is) ---
is_optimize = True
pin_memory = False