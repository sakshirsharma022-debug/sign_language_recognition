import os
import cv2
import mediapipe as mp
import pandas as pd
import numpy as np

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=2,
    min_detection_confidence=0.6
)

DATASET_PATH = r"C:\Users\Harshit Sharma\OneDrive\Desktop\ISL(V1)\data\isl_dataset\Indian"

data = []
labels = []

def calc_dist(a, b):
    return np.sqrt(
        (a.x - b.x) ** 2 +
        (a.y - b.y) ** 2 +
        (a.z - b.z) ** 2
    )

print("🔄 Extracting features...")

for label in os.listdir(DATASET_PATH):
    label_path = os.path.join(DATASET_PATH, label)
    if not os.path.isdir(label_path):
        continue

    for img_name in os.listdir(label_path):
        img_path = os.path.join(label_path, img_name)
        img = cv2.imread(img_path)
        if img is None:
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result = hands.process(img_rgb)

        if not result.multi_hand_landmarks:
            continue

        features = []

        for hand_landmarks in result.multi_hand_landmarks:
            lm = hand_landmarks.landmark

            # 21 landmarks → x,y,z
            for p in lm:
                features.extend([p.x, p.y, p.z])

            # Finger distances (important!)
            features.extend([
                calc_dist(lm[4], lm[8]),   # Thumb–Index
                calc_dist(lm[8], lm[12]),  # Index–Middle
                calc_dist(lm[12], lm[16]), # Middle–Ring
                calc_dist(lm[16], lm[20])  # Ring–Pinky
            ])

        # Pad if only one hand detected
        if len(result.multi_hand_landmarks) == 1:
            features.extend([0] * len(features))

        data.append(features)
        labels.append(str(label))

df = pd.DataFrame(data)
df["label"] = labels
df.to_csv("hand_data.csv", index=False)

print("✅ Extraction completed")
print("📊 Samples:", len(df))
print("📊 Feature length:", len(df.columns) - 1)
