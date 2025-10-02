import os, cv2, numpy as np
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

data = []
labels = []

gesture_map = {
    'Background': 0,
    'Palm': 1,
    'Fist': 2,
    'Peace': 3,
    'ThumbsUp': 4
}

dataset_path = 'dataset'

for gesture_folder in os.listdir(dataset_path):
    gesture_path = os.path.join(dataset_path, gesture_folder)
    if not os.path.isdir(gesture_path):
        continue
    label = gesture_map[gesture_folder]
    for img_file in os.listdir(gesture_path):
        img_path = os.path.join(gesture_path, img_file)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img, (64,64))
        data.append(img)
        labels.append(label)

data = np.array(data)/255.0
data = np.expand_dims(data, -1)  # grayscale
labels = to_categorical(labels, num_classes=len(gesture_map))

X_train, X_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, random_state=42)

np.save('X_train.npy', X_train)
np.save('X_test.npy', X_test)
np.save('y_train.npy', y_train)
np.save('y_test.npy', y_test)

print("✅ Data prepared and saved!")
