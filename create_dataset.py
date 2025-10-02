import os
import numpy as np
from PIL import Image

# Define gestures
gestures = ['Palm', 'Fist', 'ThumbsUp', 'Peace', 'Background']

# Create dataset folders
os.makedirs('dataset', exist_ok=True)
for gesture in gestures:
    os.makedirs(f'dataset/{gesture}', exist_ok=True)

# Create 20 random images per gesture
for gesture in gestures:
    for i in range(20):
        # Random grayscale image 64x64
        arr = np.random.randint(0, 256, (64, 64), dtype=np.uint8)
        img = Image.fromarray(arr)
        img.save(f'dataset/{gesture}/{gesture}_{i}.png')

print("✅ Sample dataset created in 'dataset/' folder")
