import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

data = []
labels = []
classes = len(os.listdir('cropped_dataset'))
class_names = sorted(os.listdir('cropped_dataset'))

for i, classname in enumerate(class_names):
    folder = os.path.join('cropped_dataset', classname)
    for img_file in os.listdir(folder):
        img_path = os.path.join(folder, img_file)
        img = Image.open(img_path).resize((30, 30))
        data.append(np.array(img))
        labels.append(i)

X = np.array(data, dtype='float32') / 255.0
y = to_categorical(labels, classes)

# Train/test split
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
