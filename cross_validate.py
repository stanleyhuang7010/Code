import cv2
import numpy as np
import glob
import os

POSITIVE_FOLDER = "training_data/ball"
NEGATIVE_FOLDER = "training_data/not_ball"
K_FOLDS = 5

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

for path in glob.glob(os.path.join(POSITIVE_FOLDER, "*.jpg")):
    img = cv2.imread(path)
    if img is None:
        continue
    features.append(extract_features(img))
    labels.append(1)

for path in glob.glob(os.path.join(NEGATIVE_FOLDER, "*.jpg")):
    img = cv2.imread(path)
    if img is None:
        continue
    features.append(extract_features(img))
    labels.append(0)

features = np.array(features, dtype=np.float32)
labels = np.array(labels, dtype=np.int32)

# --- K-fold cross-validation ---
np.random.seed(42)
indices = np.random.permutation(len(features))
fold_size = len(features) // K_FOLDS

fold_accuracies = []

for fold in range(K_FOLDS):
    test_start = fold * fold_size
    test_end = test_start + fold_size if fold < K_FOLDS - 1 else len(features)
    test_idx = indices[test_start:test_end]
    train_idx = np.concatenate([indices[:test_start], indices[test_end:]])

    X_train, y_train = features[train_idx], labels[train_idx]
    X_test, y_test = features[test_idx], labels[test_idx]

    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setKernel(cv2.ml.SVM_RBF)
    svm.setC(1)
    svm.setGamma(0.1)
    svm.train(X_train, cv2.ml.ROW_SAMPLE, y_train)

    _, pred = svm.predict(X_test)
    acc = np.mean(pred.flatten().astype(int) == y_test) * 100
    fold_accuracies.append(acc)
    print(f"Fold {fold + 1}: {acc:.1f}% accuracy")

mean_acc = np.mean(fold_accuracies)
std_acc = np.std(fold_accuracies)
print(f"\nCross-validation result: {mean_acc:.1f}% ± {std_acc:.1f}% accuracy across {K_FOLDS} folds")