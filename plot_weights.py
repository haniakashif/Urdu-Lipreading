import os
import re
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime

# --- CONFIGURATION ---
WEIGHTS_DIR = "weights"

def parse_weights():
    data = []
    
    print(f"📂 Scanning {WEIGHTS_DIR} for checkpoints...")
    
    if not os.path.exists(WEIGHTS_DIR):
        print(f"❌ Error: Folder '{WEIGHTS_DIR}' not found.")
        return pd.DataFrame()

    files = [f for f in os.listdir(WEIGHTS_DIR) if f.endswith(".pt")]
    
    if not files:
        print("❌ No .pt files found.")
        return pd.DataFrame()

    for filename in files:
        filepath = os.path.join(WEIGHTS_DIR, filename)
        
        # Get creation time to sort chronologically
        timestamp = os.path.getmtime(filepath)
        
        # --- REGEX MATCHING ---
        # 1. Try 'finetuned_loss' first (Kaggle pattern)
        loss_match = re.search(r"finetuned_loss_(\d+\.\d+)", filename)
        
        # 2. Try standard 'loss' (Local pattern)
        if not loss_match:
            loss_match = re.search(r"loss_(\d+\.\d+)", filename)

        wer_match = re.search(r"wer_(\d+\.\d+)", filename)
        cer_match = re.search(r"cer_(\d+\.\d+)", filename)
        
        if loss_match and wer_match:
            entry = {
                "filename": filename,
                "time": timestamp,
                "loss": float(loss_match.group(1)),
                "wer": float(wer_match.group(1)),
                "cer": float(cer_match.group(1)) if cer_match else 0.0
            }
            data.append(entry)
            
    # Convert to DataFrame and Sort by Time
    df = pd.DataFrame(data)
    if not df.empty:
        df = df.sort_values(by="time").reset_index(drop=True)
        # Add a "Checkpoint Index" column (1, 2, 3...) to act as the X-axis
        df["checkpoint"] = range(1, len(df) + 1)
        
    return df

def plot_progress(df):
    if df.empty:
        print("⚠️ No valid checkpoint files found to plot.")
        return

    print(f"✅ Found {len(df)} checkpoints. Generating graphs...")
    
    plt.style.use('ggplot')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: Loss
    ax1.plot(df['checkpoint'], df['loss'], label='Validation Loss', color='red', linewidth=2, marker='o')
    ax1.set_title("Validation Loss Trend")
    ax1.set_xlabel("Checkpoints (Over Time)")
    ax1.set_ylabel("CTC Loss")
    
    # --- MODIFIED: Limit Loss Y-Axis to 0-4 ---
    ax1.set_ylim(1.5, 3)
    # ------------------------------------------
    
    ax1.legend()
    ax1.grid(True)
    
    # Plot 2: WER & CER
    ax2.plot(df['checkpoint'], df['wer'], label='WER (Word Error)', color='orange', linewidth=2, marker='s')
    if df['cer'].sum() > 0: 
        ax2.plot(df['checkpoint'], df['cer'], label='CER (Char Error)', color='green', linewidth=2, marker='^')
        
    ax2.set_title("Error Rate Improvement")
    ax2.set_xlabel("Checkpoints (Over Time)")
    ax2.set_ylabel("Error Rate (Lower is Better)")
    
    # --- MODIFIED: Limit Error Y-Axis to 0-2 ---
    ax2.set_ylim(0, 2)
    # -------------------------------------------
    
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    save_path = "progress_from_weights.png"
    plt.savefig(save_path, dpi=300)
    print(f"\n📈 Graph saved to: {save_path}")
    plt.show()
    
    # Print the best result
    if not df.empty:
        best_run = df.loc[df['wer'].idxmin()]
        print("\n🏆 Best Checkpoint Found:")
        print(f"   File: {best_run['filename']}")
        print(f"   WER:  {best_run['wer']:.4f}")
        print(f"   CER:  {best_run['cer']:.4f}")
        print(f"   Loss: {best_run['loss']:.4f}")

if __name__ == "__main__":
    df = parse_weights()
    plot_progress(df)