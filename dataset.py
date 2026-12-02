import numpy as np
import cv2
import os
import torch
from torch.utils.data import Dataset
from cvtransforms import *
import pandas as pd
import json
import editdistance

class MyDataset(Dataset):
    # This 'letters' list should be the one you generated with check_chars.py
    letters = [
        ' ', 'آ', 'ا', 'ب', 'پ', 'ت', 'ٹ', 'ث', 'ج', 'چ', 'ح', 'خ', 'د', 'ڈ', 'ذ', 
        'ر', 'ڑ', 'ز', 'ژ', 'س', 'ش', 'ص', 'ض', 'ط', 'ظ', 'ع', 'غ', 'ف', 'ق', 
        'ک', 'گ', 'ل', 'م', 'ن', 'ں', 'و', 'ہ', 'ھ', 'ء', 'ی', 'ے', 'ئ'
    ] # Note: Make sure this list is your complete alphabet!

    def __init__(
        self,
        video_path, 
        anno_path,
        coords_path,
        file_list,
        vid_pad,
        txt_pad,
        phase,
    ):
        
        self.data_dir = "preprocessed_data"
        self.img_dir = os.path.join(self.data_dir, "lip_images")
        self.coord_dir = os.path.join(self.data_dir, "lip_coordinates")
        self.vid_pad = vid_pad
        self.txt_pad = txt_pad
        self.phase = phase

        if self.phase == "train":
            annotation_file = os.path.join(self.data_dir, "train_annotations.csv")
        else:
            annotation_file = os.path.join(self.data_dir, "val_annotations.csv")

        try:
            self.annotations = pd.read_csv(annotation_file)
        except FileNotFoundError:
            print(f"FATAL ERROR: Could not find {annotation_file}.")
            print("Please split your 'master_annotations.csv' into 'train_annotations.csv' and 'val_annotations.csv'")
            exit()


    def __getitem__(self, idx):
        item = self.annotations.iloc[idx]
        video_id = str(item['video_id'])
        text = str(item['text'])

        vid_path = os.path.join(self.img_dir, video_id)
        coord_path = os.path.join(self.coord_dir, f"{video_id}.json")

        vid = self._load_vid(vid_path)
        coord = self._load_coords(coord_path)
        anno = MyDataset.txt2arr(text, 1)  # labels

        if self.phase == "train":
            vid = HorizontalFlip(vid)

        vid = ColorNormalize(vid)

        # ---- lengths BEFORE padding (raw) ----
        raw_vid_len = vid.shape[0]
        raw_anno_len = anno.shape[0]

        # ---- apply padding/truncation ----
        vid   = self._padding(vid,   self.vid_pad)
        coord = self._padding(coord, self.vid_pad)
        anno  = self._padding(anno,  self.txt_pad)

        # ---- effective lengths AFTER truncation ----
        # if raw length > pad, we truncated to pad
        vid_len  = min(raw_vid_len,  self.vid_pad)
        anno_len = min(raw_anno_len, self.txt_pad)

        return {
            "vid": torch.FloatTensor(vid.transpose(3, 0, 1, 2)),
            "txt": torch.LongTensor(anno),
            "coord": torch.FloatTensor(coord),
            "txt_len": anno_len,
            "vid_len": vid_len,
        }

    def __len__(self):
        return len(self.annotations)

    def _load_vid(self, p):
        try:
            files = os.listdir(p)
        except FileNotFoundError:
            return np.zeros((1, 64, 128, 3), dtype=np.float32)
            
        files = list(filter(lambda file: file.find(".jpg") != -1, files))
        files = sorted(files, key=lambda file: int(os.path.splitext(file)[0].split('_')[-1]))
        
        if not files:
            return np.zeros((1, 64, 128, 3), dtype=np.float32)

        array = [cv2.imread(os.path.join(p, file)) for file in files]
        array = list(filter(lambda im: im is not None, array))
        
        if not array:
            return np.zeros((1, 64, 128, 3), dtype=np.float32)

        array = [
            cv2.resize(im, (128, 64), interpolation=cv2.INTER_LANCZOS4) for im in array
        ]
        array = np.stack(array, axis=0).astype(np.float32)
        return array

    def _load_coords(self, name):
        try:
            with open(name, "r") as f:
                coords_data = json.load(f)
        except FileNotFoundError:
            return np.zeros((1, 20, 2), dtype=np.float32)
            
        coords_sequence = []
        frames = sorted(coords_data.keys()) 
        
        if not frames:
            return np.zeros((1, 20, 2), dtype=np.float32)

        for frame in frames:
            flat_coords = coords_data[frame]
            
            if len(flat_coords) != 40:
                flat_coords = [0.0] * 40

            reshaped = np.array(flat_coords, dtype=np.float32).reshape(20, 2)
            reshaped = np.nan_to_num(reshaped, nan=0.0, posinf=0.0, neginf=0.0)

            coords_sequence.append(reshaped)
            
        coords_array = np.stack(coords_sequence, axis=0).astype(np.float32)
        return coords_array

    def _padding(self, array, length):
        # This is the full, correct _padding function
        
        # 1. Convert numpy array to a list of frames
        array_list = [array[_] for _ in range(array.shape[0])]
        
        # 2. Get shape of a single frame
        size = array[0].shape

        # 3. TRUNCATE if longer
        if len(array_list) > length:
            array_list = array_list[:length]
            
        # 4. PAD if shorter
        else:
            for i in range(length - len(array_list)):
                array_list.append(np.zeros(size))
        
        # 5. Stack back into a single numpy array
        return np.stack(array_list, axis=0)

    @staticmethod
    def txt2arr(txt, start):
        arr = []
        for c in list(txt):
            char_index = MyDataset.letters.index(c) if c in MyDataset.letters else 0
            arr.append(char_index + start)
        return np.array(arr)

    @staticmethod
    def arr2txt(arr, start):
        txt = []
        for n in arr:
            if n >= start:
                txt.append(MyDataset.letters[n - start])
        return "".join(txt).strip()

    @staticmethod
    def ctc_arr2txt(arr, start):
        pre = -1
        txt = []
        for n in arr:
            if pre != n and n >= start:
                if (
                    len(txt) > 0
                    and txt[-1] == " "
                    and MyDataset.letters[n - start] == " "
                ):
                    pass
                else:
                    txt.append(MyDataset.letters[n - start])
            pre = n
        return "".join(txt).strip()

    @staticmethod
    def wer(predict, truth):
        word_pairs = [(p[0].split(" "), p[1].split(" ")) for p in zip(predict, truth)]
        wer = [1.0 * editdistance.eval(p[0], p[1]) / len(p[1]) for p in word_pairs]
        return wer

    @staticmethod
    def cer(predict, truth):
        cer = [
            1.0 * editdistance.eval(p[0], p[1]) / len(p[1]) for p in zip(predict, truth)
        ]
        return cer