import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

# Directory containing cropped image folders for each class
data_dir = 'cropped_dataset'
class_names = sorted(os.listdir(data_dir))
num_classes = len(class_names)

data, labels = [], []
for i, classname in enumerate(class_names):
    folder = os.path.join(data_dir, classname)
    for img_file in os.listdir(folder):
        img_path = os.path.join(folder, img_file)
        if os.path.isfile(img_path):  # Check added here to process only files
            try:
                img = Image.open(img_path).resize((30, 30)).convert('RGB')
                data.append(np.array(img))
                labels.append(i)
            except Exception as e:
                print(f'Error loading image {img_path}:', e)

X = np.array(data, dtype='float32') / 255.0
y = to_categorical(labels, num_classes)

# Split into training and validation dataset
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

print(f'Training samples: {X_train.shape[0]}, Validation samples: {X_val.shape[0]}')
