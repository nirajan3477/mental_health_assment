import os
import cv2
import time
import numpy as np
from tensorflow.keras.models import load_model

# Emotion mapping
emotion_map = {
    0: 'angry',
    1: 'disgust',
    2: 'fear',
    3: 'happy',
    4: 'sad',
    5: 'surprise',
    6: 'neutral'
}

def detect_and_predict_emotion(model_path='emotion_detection_model.h5'):
    # Load the trained model
    model = load_model(model_path)

    # Load Haar Cascade for face detection
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    # Create save directory for detected face images
    save_dir = 'detected_faces'
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # Start video capture
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot access the webcam.")
        return

    print("Press ESC to exit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture frame.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)

        if len(faces) == 0:
            print("No faces detected in this frame.")

        for (x, y, w, h) in faces:
            print(f"Face detected at [{x}, {y}, {w}, {h}]")

            roi_gray = gray[y:y+h, x:x+w]
            try:
                roi_gray_resized = cv2.resize(roi_gray, (48, 48)) / 255.0
            except Exception as e:
                print(f"Error resizing face ROI: {e}")
                continue

            roi_reshaped = roi_gray_resized.reshape(1, 48, 48, 1)

            # Predict emotion
            prediction = model.predict(roi_reshaped, verbose=0)
            emotion_index = np.argmax(prediction)
            emotion_label = emotion_map.get(emotion_index, 'unknown')

            print(f"Prediction vector: {prediction}")
            print(f"Predicted emotion: {emotion_label}")

            # Draw rectangle and label on original frame
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            cv2.putText(frame, emotion_label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (0, 255, 0), 2)

            # Save the detected face image
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            filename = f"{emotion_label}_{timestamp}.jpg"
            save_path = os.path.join(save_dir, filename)
            cv2.imwrite(save_path, roi_gray)
            print(f"Saved face image: {save_path}")

            # Show cropped face for debugging
            cv2.imshow('Detected Face', roi_gray)

        # Show full frame with rectangles
        cv2.imshow('Real-Time Emotion Detection', frame)

        # ESC key to break
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    model_path = 'emotion_detection_model.h5'
    if not os.path.exists(model_path):
        print("Model file not found. Please train the model first.")
    else:
        detect_and_predict_emotion(model_path)
