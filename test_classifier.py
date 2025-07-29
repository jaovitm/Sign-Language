import cv2
import mediapipe as mp
import os
import pickle
import numpy as np

cap = cv2.VideoCapture(0)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)

model_dict = pickle.load(open('model.pickle', 'rb'))
model = model_dict['model']
labels_dict = {0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E', 5: 'F', 6: 'G', 7: 'H',
               8: 'I', 9: 'K'}
while True:
    
    data_aux = []
    ret, img = cap.read()
    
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
            
        for i in range(len(hand_landmarks.landmark)):
               x = hand_landmarks.landmark[i].x
               y = hand_landmarks.landmark[i].y 
               z =hand_landmarks.landmark[i].z
               data_aux.append(x)
               data_aux.append(y)
    
        if len(data_aux) > 0:

            prediction = model.predict([np.asarray(data_aux)])
            
            predicted_character = labels_dict[int(prediction[0])]
            
            print(predicted_character)
    
    cv2.imshow('frame', img)
    cv2.waitKey(1)
    
cap.release()
cv2.destroyAllWindows()