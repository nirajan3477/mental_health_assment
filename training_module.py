import os
import numpy as np
import cv2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
emotion_map = {
    'angry': 0,
    'disgust': 1,
    'fear': 2,
    'happy': 3,
    'sad': 4,
    'surprise': 5,
    'neutral': 6
}
def load_images_from_folder(dataset_path, subfolder='train'):
    images, labels = [], []
    valid_extensions = ['.jpg', '.jpeg', '.png']
    base_path = os.path.join(dataset_path, subfolder)
    print(f"Looking in: {base_path}")
    for emotion, label in emotion_map.items():
        emotion_folder = os.path.join(base_path, emotion)
        if not os.path.exists(emotion_folder):
            print(f" Folder not found: {emotion_folder}")
            continue
        emotion_images_count = 0
        for filename in os.listdir(emotion_folder):
            img_path = os.path.join(emotion_folder, filename)
            if os.path.splitext(filename)[1].lower() in valid_extensions:
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    try:
                        img = cv2.resize(img, (48, 48))
                        images.append(img)
                        labels.append(label)
                        emotion_images_count += 1
                    except Exception as e:
                        print(f"Error processing {img_path}: {e}")
        print(f" Loaded {emotion_images_count} images for '{emotion}'")
    return np.array(images), np.array(labels)
def train_and_save_model(dataset_path, save_path='emotion_detection_model.h5'):
    images, labels = load_images_from_folder(dataset_path, subfolder='train')
    if len(images) == 0 or len(labels) == 0:
        print(" No images or labels loaded. Please check your dataset path and structure.")
        return
    print(f" Total images loaded: {len(images)}")
    images = images / 255.0
    images = images.reshape(-1, 48, 48, 1)
    labels = to_categorical(labels, num_classes=len(emotion_map))
    X_train, X_val, y_train, y_val = train_test_split(images, labels, test_size=0.4, random_state=42)
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(48, 48, 1)),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(len(emotion_map), activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    print(" Training the model...")
    model.fit(X_train, y_train, epochs=10, batch_size=32, validation_data=(X_val, y_val))
    model.save(save_path)
    print(f" Model saved to '{save_path}'")
    loss, accuracy = model.evaluate(X_val, y_val)
    print(f" Validation Accuracy: {accuracy:.4f}")
if __name__ == '__main__':
    dataset_path = 'fer2013'
    model_path = 'emotion_detection_model1.h5'
    train_and_save_model(dataset_path, save_path=model_path)