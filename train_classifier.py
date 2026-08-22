import cv2
import numpy as np
import glob
import os

POSITIVE_FOLDER = "training_data/ball"
NEGATIVE_FOLDER = "training_data/not_ball"
MODEL_OUTPUT = "ball_classifier_svm.xml"

def extract_features(image):
    """
    Given a small cropped image, compute a set of descriptive numbers:
    average hue, saturation, value, and how circular/blob-like it is.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    avg_hue = np.mean(hsv[:, :, 0])
    avg_sat = np.mean(hsv[:, :, 1])
    avg_val = np.mean(hsv[:, :, 2])

    # Circularity: how much of the crop's color is concentrated in a round blob
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    circularity = 0
    if contours:
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        perimeter = cv2.arcLength(largest, True)
        if perimeter > 0:
            circularity = (4 * np.pi * area) / (perimeter ** 2)

    return [avg_hue, avg_sat, avg_val, circularity]

# --- Load and process all training images ---
features = []
labels = []

positive_paths = glob.glob(os.path.join(POSITIVE_FOLDER, "*.jpg"))
negative_paths = glob.glob(os.path.join(NEGATIVE_FOLDER, "*.jpg"))

print(f"Loading {len(positive_paths)} positive (ball) examples...")
for path in positive_paths:
    img = cv2.imread(path)
    if img is None:
        continue
    features.append(extract_features(img))
    labels.append(1)  # 1 = ball

print(f"Loading {len(negative_paths)} negative (not-ball) examples...")
for path in negative_paths:
    img = cv2.imread(path)
    if img is None:
        continue
    features.append(extract_features(img))
    labels.append(0)  # 0 = not ball

features = np.array(features, dtype=np.float32)
labels = np.array(labels, dtype=np.int32)

print(f"\nTotal training samples: {len(features)}")
print(f"Feature example (first sample): {features[0]}")

# --- Train the SVM ---
svm = cv2.ml.SVM_create()
svm.setType(cv2.ml.SVM_C_SVC)
svm.setKernel(cv2.ml.SVM_RBF)  # RBF handles non-linear boundaries better than linear
svm.setC(10)
svm.setGamma(0.5)

print("\nTraining SVM...")
svm.train(features, cv2.ml.ROW_SAMPLE, labels)

svm.save(MODEL_OUTPUT)
print(f"Model saved as: {MODEL_OUTPUT}")

# --- Quick sanity check: test the model on its own training data ---
_, predictions = svm.predict(features)
predictions = predictions.flatten().astype(int)
accuracy = np.mean(predictions == labels) * 100
print(f"\nTraining accuracy (on training data itself): {accuracy:.1f}%")