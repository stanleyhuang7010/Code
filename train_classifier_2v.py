import cv2
import numpy as np
import glob
import os

POSITIVE_FOLDER = "training_data/ball"
NEGATIVE_FOLDER = "training_data/not_ball"
MODEL_OUTPUT = "ball_classifier_svm.xml"
TEST_SPLIT = 0.2  # hold out 20% of data for testing, never train on it

def extract_features(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    avg_hue = np.mean(hsv[:, :, 0])
    avg_sat = np.mean(hsv[:, :, 1])
    avg_val = np.mean(hsv[:, :, 2])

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

features = []
labels = []

positive_paths = glob.glob(os.path.join(POSITIVE_FOLDER, "*.jpg"))
negative_paths = glob.glob(os.path.join(NEGATIVE_FOLDER, "*.jpg"))

for path in positive_paths:
    img = cv2.imread(path)
    if img is None:
        continue
    features.append(extract_features(img))
    labels.append(1)

for path in negative_paths:
    img = cv2.imread(path)
    if img is None:
        continue
    features.append(extract_features(img))
    labels.append(0)

features = np.array(features, dtype=np.float32)
labels = np.array(labels, dtype=np.int32)

# --- Shuffle and split into train/test sets ---
np.random.seed(42)  # for reproducibility
indices = np.random.permutation(len(features))
split_point = int(len(features) * (1 - TEST_SPLIT))

train_idx, test_idx = indices[:split_point], indices[split_point:]
X_train, y_train = features[train_idx], labels[train_idx]
X_test, y_test = features[test_idx], labels[test_idx]

print(f"Training on {len(X_train)} samples, testing on {len(X_test)} held-out samples")

svm = cv2.ml.SVM_create()
svm.setType(cv2.ml.SVM_C_SVC)
svm.setKernel(cv2.ml.SVM_RBF)
svm.setC(0.5)     # was 1
svm.setGamma(0.05)  # was 0.1

svm.train(X_train, cv2.ml.ROW_SAMPLE, y_train)
svm.save(MODEL_OUTPUT)
print(f"Model saved as: {MODEL_OUTPUT}")

# --- Evaluate on TRAINING data (expect this to look good, less meaningful) ---
_, train_pred = svm.predict(X_train)
train_acc = np.mean(train_pred.flatten().astype(int) == y_train) * 100
print(f"\nTraining accuracy: {train_acc:.1f}%")

# --- Evaluate on TEST data (the real, honest measure) ---
_, test_pred = svm.predict(X_test)
test_acc = np.mean(test_pred.flatten().astype(int) == y_test) * 100
print(f"Test accuracy (on unseen data): {test_acc:.1f}%")