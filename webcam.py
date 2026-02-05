import cv2
import mediapipe as mp
import numpy as np
import pickle
from tensorflow.keras.models import load_model

# 1. Load the Model and the Label Encoder
model = load_model('isl_cnn_model.h5')
with open('label_encoder.pkl', 'rb') as f:
    label_encoder = pickle.load(f)

# 2. Setup MediaPipe
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.7)

def calc_dist(a, b):
    return np.sqrt((a.x - b.x)**2 + (a.y - b.y)**2 + (a.z - b.z)**2)

# 3. Open Webcam
cap = cv2.VideoCapture(0)

print("Starting Webcam... Press 'q' to exit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Flip the frame for a mirror effect
    frame = cv2.flip(frame, 1)
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        features = []
        
        # Process landmarks for detected hands
        for hand_landmarks in results.multi_hand_landmarks:
            # Draw landmarks on the screen for your presentation
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            lm = hand_landmarks.landmark
            
            # Extract x, y, z for all 21 points
            for p in lm:
                features.extend([p.x, p.y, p.z])
            
            # Calculate the 4 specific finger distances
            features.extend([
                calc_dist(lm[4], lm[8]),   # Thumb–Index
                calc_dist(lm[8], lm[12]),  # Index–Middle
                calc_dist(lm[12], lm[16]), # Middle–Ring
                calc_dist(lm[16], lm[20])  # Ring–Pinky
            ])

        # IMPORTANT: Padding logic to match training shape (2 hands)
        # If only one hand is detected, we add 67 zeros (21*3 + 4 distances)
        if len(results.multi_hand_landmarks) == 1:
            features.extend([0] * (21 * 3 + 4))

        # If more than 2 hands (unlikely), trim it; if 2 hands, it's already full
        # This ensures the input size is always exactly what the model expects
        input_data = np.array(features[:134]).reshape(1, 134, 1)

        # 4. Make Prediction
        prediction = model.predict(input_data, verbose=0)
        pred_class = np.argmax(prediction)
        confidence = np.max(prediction)
        
        label = label_encoder.inverse_transform([pred_class])[0]

        # Display result if confidence is high enough
        if confidence > 0.6:
            cv2.putText(frame, f'Sign: {label} ({confidence*100:.1f}%)', 
                        (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow('Indian Sign Language Recognition', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()