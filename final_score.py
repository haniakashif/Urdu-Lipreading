import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import MyDataset
from model import LipCoordNet
import options as opt
import numpy as np
import os
import editdistance
from tqdm import tqdm

def ctc_decode(y):
    y = y.argmax(-1)
    return [MyDataset.ctc_arr2txt(y[_], start=1) for _ in range(y.size(0))]

def evaluate():
    # 1. Setup
    device = torch.device("cpu") # Use CPU locally
    print(f"--- Calculating Final Metrics on {device} ---")

    # 2. Load Model
    model = LipCoordNet()
    model = model.to(device)
    
    # POINT THIS TO YOUR SAVED WEIGHT FILE
    weight_path = "weights/LipCoordNet_Urdu_finetuned_loss_2.188570976257324_wer_0.981042654028436_cer_1.1612425242608893.pt" 
    
    if not os.path.exists(weight_path):
        print(f"❌ Error: Could not find {weight_path}")
        return

    print(f"Loading weights...")
    checkpoint = torch.load(weight_path, map_location=device)
    
    # Fix dictionary keys if needed
    new_state_dict = {}
    for k, v in checkpoint.items():
        name = k.replace("module.", "")
        new_state_dict[name] = v
        
    model.load_state_dict(new_state_dict, strict=False)
    model.eval()

    # 3. Load Validation Data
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
    
    loader = DataLoader(
        dataset,
        batch_size=1, # Batch size 1 for safety on CPU
        shuffle=False,
        num_workers=0
    )
    
    print(f"Evaluating {len(dataset)} samples...")
    
    cer_list = []
    wer_list = []
    
    with torch.no_grad():
        for i, input_data in enumerate(tqdm(loader)):
            vid = input_data.get("vid").to(device)
            coord = input_data.get("coord").to(device)
            txt = input_data.get("txt").to(device)
            
            y = model(vid, coord)
            
            prediction = ctc_decode(y)[0]
            truth = MyDataset.arr2txt(txt[0], start=1)
            
            # Calc Metrics
            dist_c = editdistance.eval(prediction, truth)
            cer = dist_c / len(truth) if len(truth) > 0 else 1.0
            
            dist_w = editdistance.eval(prediction.split(), truth.split())
            wer = dist_w / len(truth.split()) if len(truth.split()) > 0 else 1.0
            
            cer_list.append(cer)
            wer_list.append(wer)

    print("\n" + "="*40)
    print("   FINAL MODEL RESULTS   ")
    print("="*40)
    print(f"✅ Average CER: {np.mean(cer_list)*100:.2f}%")
    print(f"✅ Average WER: {np.mean(wer_list)*100:.2f}%")
    print("="*40)

if __name__ == "__main__":
    evaluate()