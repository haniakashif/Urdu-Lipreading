import cv2
import os
import dlib
import numpy as np
import pandas as pd
import json
import mediapipe as mp

# --- CONFIGURATION ---
DLIB_PREDICTOR_PATH = "shape_predictor_68_face_landmarks.dat"
CSV_FILE = "annotations.csv"
OUTPUT_DATA_DIR = "preprocessed_data"
OUT_IMG_DIR = os.path.join(OUTPUT_DATA_DIR, "lip_images")
OUT_COORD_DIR = os.path.join(OUTPUT_DATA_DIR, "lip_coordinates")
TARGET_SIZE = (128, 64) # (Width, Height)
MOUTH_LANDMARK_indices = list(range(48, 68))
CROP_PADDING = 15

# --- INITIALIZE TOOLS ---
print("Loading dlib predictor and MediaPipe detector...")
if not os.path.exists(DLIB_PREDICTOR_PATH):
    print(f"Error: dlib predictor file not found at {DLIB_PREDICTOR_PATH}")
    exit()
    
predictor = dlib.shape_predictor(DLIB_PREDICTOR_PATH)
mp_face_detection = mp.solutions.face_detection
detector = mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)

# --- LOAD ANNOTATIONS ---
try:
    df = pd.read_csv(CSV_FILE)
    annotations = [{"filename": row['clip_path'], "word": row['word']} for _, row in df.iterrows()]
    if not annotations:
        print("CSV loaded, but no annotations found.")
        exit()
except FileNotFoundError:
    print(f"Error: Annotation file not found at {CSV_FILE}")
    exit()
except KeyError:
    print(f"Error: Missing 'clip_path' or 'word' column in {CSV_FILE}.")
    exit()

os.makedirs(OUT_IMG_DIR, exist_ok=True)
os.makedirs(OUT_COORD_DIR, exist_ok=True)

print(f"Starting preprocessing. Found {len(annotations)} clips.")

master_annotations = []
skip_reason_path = 0
skip_reason_open = 0
skip_reason_no_face = 0

# --- START PROCESSING LOOP ---
for index, entry in enumerate(annotations):
    clip_filename = entry['filename'] 
    text_label = entry['word']
    video_path = clip_filename 
    
    if not os.path.exists(video_path):
        skip_reason_path += 1
        continue

    base_clip_name = os.path.basename(video_path).replace('.mp4', '')
    video_id = f"{base_clip_name}_{index:05d}"
    
    video_img_folder = os.path.join(OUT_IMG_DIR, video_id)
    os.makedirs(video_img_folder, exist_ok=True)
    
    coord_json_path = os.path.join(OUT_COORD_DIR, f"{video_id}.json")
    
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        skip_reason_open += 1
        continue
        
    frame_count = 0
    frame_coords = {}
    processed_any_frames = False
    
    frame_height, frame_width = None, None

    while cap.isOpened():
        ret, frame = cap.read()
        
        if not ret or frame is None:
            break
        
        if frame_height is None:
            frame_height, frame_width, _ = frame.shape
            if frame_width == 0 or frame_height == 0:
                break 

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = detector.process(rgb_frame)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = np.ascontiguousarray(gray, dtype=np.uint8)

        if not results.detections:
            continue
            
        detection = results.detections[0]
        box = detection.location_data.relative_bounding_box
        
        x = int(box.xmin * frame_width)
        y = int(box.ymin * frame_height)
        w = int(box.width * frame_width)
        h = int(box.height * frame_height)
        
        dlib_rect = dlib.rectangle(x, y, x + w, y + h)

        try:
            shape = predictor(gray, dlib_rect)
        except RuntimeError:
            continue
        
        processed_any_frames = True
        coords = np.array([(shape.part(i).x, shape.part(i).y) for i in MOUTH_LANDMARK_indices])
        
        # Normalize coords by original frame size
        coords_normalized = coords.astype(np.float32)
        coords_normalized[:, 0] /= frame_width
        coords_normalized[:, 1] /= frame_height

        (x, y, w, h) = cv2.boundingRect(coords)
        
        x_pad = max(x - CROP_PADDING, 0)
        y_pad = max(y - CROP_PADDING, 0)
        y_max = min(y_pad + h + (CROP_PADDING*2), frame.shape[0])
        x_max = min(x_pad + w + (CROP_PADDING*2), frame.shape[1])

        crop = gray[y_pad:y_max, x_pad:x_max]
        
        if crop.size == 0:
            continue
            
        resized_crop = cv2.resize(crop, TARGET_SIZE, interpolation=cv2.INTER_LANCZOS4)
        
        frame_name = f"frame_{frame_count:05d}.jpg"
        cv2.imwrite(os.path.join(video_img_folder, frame_name), resized_crop)
        
        # Save the normalized coordinates
        frame_coords[frame_name] = coords_normalized.flatten().tolist()
        
        frame_count += 1

    cap.release()

    if processed_any_frames:
        with open(coord_json_path, 'w') as f:
            json.dump(frame_coords, f)
        master_annotations.append({'video_id': video_id, 'text': text_label})
    else:
        skip_reason_no_face += 1
        if os.path.exists(video_img_folder):
            os.rmdir(video_img_folder)

    
    if index % 1000 == 0 and index > 0:
        total_skipped = skip_reason_path + skip_reason_open + skip_reason_no_face
        print(f"... processed item {index}/{len(annotations)}. Total clips skipped so far: {total_skipped}")

detector.close()
print("Preprocessing complete.")

master_df = pd.DataFrame(master_annotations)

# --- *** THIS IS THE NEW PART *** ---
print("Shuffling master annotations to ensure unbiased split...")
# Shuffle the DataFrame (frac=1 means 100%) and reset the index
master_df = master_df.sample(frac=1).reset_index(drop=True)
print("Shuffling complete.")
# --- *** END NEW PART *** ---

master_df.to_csv(os.path.join(OUTPUT_DATA_DIR, "master_annotations.csv"), index=False)
print(f"Master annotation file created at: {os.path.join(OUTPUT_DATA_DIR, 'master_annotations.csv')}")
print(f"Total clips successfully processed: {len(master_annotations)}")
print(f"Total clips skipped: {skip_reason_path + skip_reason_open + skip_reason_no_face}")