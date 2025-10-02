import cv2
import numpy as np
import tensorflow as tf

# Load model
model = tf.keras.models.load_model("gesture_model.h5")

# Load class names (manually for now, later we can automate from dataset)
class_names = ["Palm", "I", "Fist", "Thumbs Up", "Thumbs Down"]

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)


while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (64,64))
    reshaped = resized.reshape(1,64,64,1) / 255.0

    prediction = model.predict(image)
    print("Raw prediction:", prediction)
    print("Predicted class:", np.argmax(prediction))


    prediction = model.predict(reshaped)
    class_id = np.argmax(prediction)
    label = class_names[class_id]

    cv2.putText(frame, f"Prediction: {label}", (10,50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Hand Gesture Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
