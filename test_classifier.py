import cv2
import mediapipe as mp
import os
import pickle
import numpy as np

cap = cv2.VideoCapture(0)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Set max_num_hands=1 for single hand detection
hands = mp_hands.Hands(static_image_mode=False, min_detection_confidence=0.3)

model_dict = pickle.load(open('model.pickle', 'rb'))
model = model_dict['model']

# Check how many features the model expects
print(f"Model expects {model.n_features_in_} features")

labels_dict = {0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E', 5: 'F', 6: 'G', 7: 'H',
               8: 'I', 9: 'K'}

while True:
    data_aux = []
    x_ = []
    y_ = []
    
    ret, img = cap.read()
    
    if not ret:
        break
    
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(img_rgb)
    
    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                img,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style())
            
            # Extract features from single hand
            for landmark in hand_landmarks.landmark:
                x_.append(landmark.x)
                y_.append(landmark.y)
                data_aux.extend([landmark.x, landmark.y])
        
        # For single hand, we should have 42 features
        if len(data_aux) == 42:
            try:
                prediction = model.predict([np.asarray(data_aux)])
                predicted_character = labels_dict[int(prediction[0])]
                
                # Visual feedback
                if x_ and y_:
                    H, W, _ = img.shape
                    x1 = int(min(x_) * W) - 10
                    y1 = int(min(y_) * H) - 10
                    x2 = int(max(x_) * W) - 10
                    y2 = int(max(y_) * H) - 10
                    
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), 4)
                    cv2.putText(img, predicted_character, (x1, y1 - 10), 
                              cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3, cv2.LINE_AA)
                
                print(f"Predicted: {predicted_character}")
                
            except Exception as e:
                print(f"Prediction error: {e}")
    
    cv2.imshow('Sign Language Detection', img)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()