import cv2
import json
import time
from deepface import DeepFace

# Load face cascade classifier
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Confidence threshold - below this, show "Neutral" instead
CONFIDENCE_THRESHOLD = 40  # percent

# Skip frames - only run emotion detection every N frames
SKIP_FRAMES = 5

# Output file for emotion log
OUTPUT_FILE = "emotions.json"

# Start capturing video
cap = cv2.VideoCapture(0)

# Track frame count and cached results
frame_count = 0
cached_results = []  # List of (x, y, w, h, label) tuples

# Timestamp tracking
start_time = time.time()
emotion_log = []  # List of all emotion detections

while True:
    # Capture frame-by-frame
    ret, frame = cap.read()

    # Flip frame horizontally (mirror effect)
    frame = cv2.flip(frame, 1)

    # Only run detection every SKIP_FRAMES frames
    if frame_count % SKIP_FRAMES == 0:
        # Convert frame to grayscale
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Convert grayscale frame to RGB format
        rgb_frame = cv2.cvtColor(gray_frame, cv2.COLOR_GRAY2RGB)

        # Detect faces in the frame
        faces = face_cascade.detectMultiScale(gray_frame, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

        # Clear cached results
        cached_results = []

        for face_id, (x, y, w, h) in enumerate(faces):
            # Extract the face ROI (Region of Interest)
            face_roi = rgb_frame[y:y + h, x:x + w]

            # Perform emotion analysis on the face ROI
            result = DeepFace.analyze(face_roi, actions=['emotion'], enforce_detection=False)

            # Get dominant emotion and its confidence
            emotion = result[0]['dominant_emotion']
            confidence = result[0]['emotion'][emotion]

            # If confidence is low, show Neutral instead
            if confidence < CONFIDENCE_THRESHOLD:
                label = "Neutral"
            else:
                label = f"{emotion} ({confidence:.0f}%)"

            # Cache the result
            cached_results.append((x, y, w, h, label))

            # Log emotion with timestamp
            timestamp = time.time() - start_time
            emotion_log.append({
                "timestamp": round(timestamp, 2),
                "face_id": face_id,
                "emotion": emotion,
                "confidence": round(float(confidence), 1)
            })

    # Draw cached results on every frame
    for (x, y, w, h, label) in cached_results:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    # Display the resulting frame
    cv2.imshow('Real-time Emotion Detection', frame)

    frame_count += 1

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the capture and close all windows
cap.release()
cv2.destroyAllWindows()

# Save emotion log to JSON file
with open(OUTPUT_FILE, "w") as f:
    json.dump(emotion_log, f, indent=2)
print(f"Saved {len(emotion_log)} emotion records to {OUTPUT_FILE}")
