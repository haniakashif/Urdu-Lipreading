import torch
from dataset import MyDataset
from model import LipCoordNet
import options as opt
import numpy as np
import os
import editdistance

def clean_prediction(text):
    """
    Heuristic to remove common CTC trailing noise (The 'nn' issue).
    """
    # Specific suffixes observed in your training logs
    noise_suffixes = ["نین", "نن", "ین", "ن"]
    
    # Try to remove the longest suffix found
    for suffix in noise_suffixes:
        if text.endswith(suffix):
            # Only strip if it doesn't delete the *entire* word
            if len(text) > len(suffix):
                return text[:-len(suffix)]
    
    return text

def calculate_metrics(prediction, truth):
    """Calculates CER and WER for a single sample."""
    # Character Error Rate
    # Distance / Length of Truth
    dist_c = editdistance.eval(prediction, truth)
    cer = dist_c / len(truth) if len(truth) > 0 else 1.0

    # Word Error Rate (Split by space)
    pred_words = prediction.split()
    truth_words = truth.split()
    dist_w = editdistance.eval(pred_words, truth_words)
    wer = dist_w / len(truth_words) if len(truth_words) > 0 else 1.0
    
    return cer, wer

def ctc_decode(y):
    y = y.argmax(-1)
    return [MyDataset.ctc_arr2txt(y[_], start=1) for _ in range(y.size(0))]

def run_demo():
    # 1. Setup
    device = torch.device("cpu")
    print(f"--- Loading Model on {device} ---")

    model = LipCoordNet()
    model = model.to(device)
    
    if not os.path.exists(opt.weights):
        print(f"❌ Error: Weight file not found: {opt.weights}")
        return

    print(f"Loading weights from: {opt.weights}")
    checkpoint = torch.load(opt.weights, map_location=device)
    
    new_state_dict = {}
    for k, v in checkpoint.items():
        name = k.replace("module.", "")
        new_state_dict[name] = v
        
    model.load_state_dict(new_state_dict, strict=False)
    model.eval()

    # 2. Load Data
    print("Loading Validation Dataset...")
    dataset = MyDataset(
        opt.video_path,
        opt.anno_path,
        opt.coords_path,
        opt.val_list,
        opt.vid_padding,
        opt.txt_padding,
        "test",
    )
    
    print("\n" + "="*70)
    print("   URDU LIP READING DEMO (With Noise Cleaning & Metrics)   ")
    print("="*70)
    
    indices = list(range(len(dataset)))
    np.random.shuffle(indices)

    # Metric Accumulators
    total_cer = []
    total_wer = []

    with torch.no_grad():
        for i in indices:
            input_data = dataset[i]
            
            vid = input_data.get("vid").unsqueeze(0).to(device)
            coord = input_data.get("coord").unsqueeze(0).to(device)
            txt = input_data.get("txt").unsqueeze(0).to(device)
            
            # Forward
            y = model(vid, coord)
            
            # Raw Decode
            raw_prediction = ctc_decode(y)[0]
            truth = MyDataset.arr2txt(txt[0], start=1)
            
            # --- APPLY HEURISTIC CLEANUP ---
            cleaned_prediction = clean_prediction(raw_prediction)
            
            # --- CALCULATE METRICS ---
            cer, wer = calculate_metrics(cleaned_prediction, truth)
            total_cer.append(cer)
            total_wer.append(wer)
            
            # Display
            print(f"\n🎥 Sample Index: {i}")
            print(f"🟢 Truth:           {truth}")
            print(f"🟡 Raw Output:      {raw_prediction}")
            print(f"🔵 Cleaned Output:  {cleaned_prediction}")
            
            print("-" * 30)
            if cleaned_prediction.replace(" ", "") == truth.replace(" ", ""):
                print("✅ STATUS: CORRECT MATCH")
            else:
                print("❌ STATUS: MISMATCH")
            
            print(f"📊 Sample CER: {cer:.2f} | WER: {wer:.2f}")
            print(f"📈 Running Avg CER: {np.mean(total_cer):.4f} | WER: {np.mean(total_wer):.4f}")
            print("=" * 70)

            try:
                input("[Enter] for next sample...")
            except KeyboardInterrupt:
                print("\n\n--- FINAL SUMMARY ---")
                print(f"Total Samples Tested: {len(total_cer)}")
                print(f"Final Average CER: {np.mean(total_cer):.4f}")
                print(f"Final Average WER: {np.mean(total_wer):.4f}")
                break

if __name__ == "__main__":
    run_demo()