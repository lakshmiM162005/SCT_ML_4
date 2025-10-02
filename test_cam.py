import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model('gesture_model.h5')

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
gesture_labels = ['Background','Palm','Fist','Peace','ThumbsUp']

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (64,64))
    img = img.astype('float32') / 255.0
    img = np.expand_dims(img, axis=(0,-1))  # shape (1,64,64,1)

    prediction = model.predict(img)
    class_index = np.argmax(prediction)
    label = gesture_labels[class_index]

    cv2.putText(frame, label, (10,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.imshow('Hand Gesture Recognition', frame)

    if cv2.waitKey(1) & 0xFF == 27:  # Esc key to exit
        break

cap.release()
cv2.destroyAllWindows()
