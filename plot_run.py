import os
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import matplotlib.pyplot as plt
import pandas as pd

# --- CONFIGURATION ---
# Replace this with the path to the specific run folder you downloaded
# Example: "runs/Dec05_02-59-32_DESKTOP-SRQK7RB"
LOG_DIR = r"C:\Users\sajal\OneDrive - Habib University\Documents\DL project\runs\Dec04_10-56-43_8bea8684d58c" 
# (Make sure this path points to the folder containing the 'events.out.tfevents' file)

def extract_scalars(log_dir):
    print(f"Loading events from: {log_dir}")
    
    # Find the event file
    event_files = [f for f in os.listdir(log_dir) if "tfevents" in f]
    if not event_files:
        print("❌ No event file found in this directory.")
        return None
    
    event_path = os.path.join(log_dir, event_files[0])
    
    # Load the event file
    ea = EventAccumulator(event_path)
    ea.Reload()
    
    tags = ea.Tags()['scalars']
    print(f"✅ Found tags: {tags}")
    
    data = {}
    
    # Extract specific metrics
    metrics_to_plot = ['train loss', 'val loss', 'wer', 'cer']
    
    for tag in metrics_to_plot:
        if tag in tags:
            events = ea.Scalars(tag)
            steps = [e.step for e in events]
            values = [e.value for e in events]
            data[tag] = pd.DataFrame({"step": steps, "value": values})
        else:
            print(f"⚠️ Warning: Tag '{tag}' not found in logs.")
            
    return data

def plot_metrics(data):
    if not data:
        return

    # Set up the plot style
    plt.style.use('ggplot')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot 1: Loss
    if 'train loss' in data:
        ax1.plot(data['train loss']['step'], data['train loss']['value'], label='Train Loss', color='blue', alpha=0.6)
    if 'val loss' in data:
        ax1.plot(data['val loss']['step'], data['val loss']['value'], label='Validation Loss', color='red', linewidth=2)
    
    ax1.set_title("Training vs Validation Loss")
    ax1.set_xlabel("Steps")
    ax1.set_ylabel("Loss (CTC)")
    ax1.legend()
    ax1.grid(True)

    # Plot 2: Error Rates (WER/CER)
    if 'wer' in data:
        ax1_b = ax2.twinx() # Create secondary axis if ranges differ drastically, or just plot on same
        ax2.plot(data['wer']['step'], data['wer']['value'], label='WER (Word Error)', color='orange', linewidth=2)
    if 'cer' in data:
        ax2.plot(data['cer']['step'], data['cer']['value'], label='CER (Char Error)', color='green', linewidth=2)
        
    ax2.set_title("Error Metrics (Lower is Better)")
    ax2.set_xlabel("Steps")
    ax2.set_ylabel("Error Rate")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig("training_results.png", dpi=300)
    print("\n✅ Graph saved as 'training_results.png'")
    plt.show()

if __name__ == "__main__":
    data = extract_scalars(LOG_DIR)
    plot_metrics(data)