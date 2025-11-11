import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt

# --------- Data Loading and Preprocessing ---------
data_dir = 'cropped_dataset'
class_names = sorted(os.listdir(data_dir))
num_classes = len(class_names)

print(f'Found {num_classes} classes:', class_names)

data, labels = [], []
for i, classname in enumerate(class_names):
    folder = os.path.join(data_dir, classname)
    for img_file in os.listdir(folder):
        img_path = os.path.join(folder, img_file)
        if os.path.isfile(img_path):  # only process files
            try:
                img = Image.open(img_path).convert('RGB').resize((30, 30))
                data.append(np.array(img))
                labels.append(i)
            except Exception as e:
                print(f'Error loading image {img_path}:', e)

X = np.array(data, dtype='float32') / 255.0
y = to_categorical(labels, num_classes)

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
print(f'Training samples: {X_train.shape[0]}, Validation samples: {X_val.shape[0]}')

# --------- Compute Class Weights ---------
labels_np = np.array(labels)
class_weights = compute_class_weight('balanced', classes=np.arange(num_classes), y=labels_np)
class_weight_dict = dict(enumerate(class_weights))
print("Class weights:", class_weight_dict)

# --------- CNN Model Building and Training ---------
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(30,30,3)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

print('Starting training...')
history = model.fit(X_train, y_train, epochs=15, batch_size=32,
                   validation_data=(X_val, y_val),
                   class_weight=class_weight_dict)  # <-- balanced training

model.save('indian_traffic_sign_cnn.h5')
print('Model saved as indian_traffic_sign_cnn.h5')

plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.show()
