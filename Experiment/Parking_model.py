import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical

# Set up dataset
data_dir = 'dataset'
class_names = ['no_parking', 'Unknown']

data, labels = [], []
for idx, classname in enumerate(class_names):
    folder = os.path.join(data_dir, classname)
    for img_file in os.listdir(folder):
        img_path = os.path.join(folder, img_file)
        if os.path.isfile(img_path):
            img = Image.open(img_path).convert('RGB').resize((64, 64))
            data.append(np.array(img))
            labels.append(idx)

X = np.array(data, 'float32') / 255.0
y = to_categorical(labels, 2)  # 2 classes

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# CNN binary classifier
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(64,64,3)),
    MaxPooling2D((2,2)),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D((2,2)),
    Flatten(),
    Dense(64, activation='relu'),
    Dropout(0.4),
    Dense(2, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=10, batch_size=8, validation_data=(X_val, y_val))
model.save('no_parking_model.h5')
