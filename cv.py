import cv2
import numpy as np

INPUT_VIDEO = "INPUT_VIDEO.mp4"  # update to match your actual filename
OUTPUT_VIDEO = "cv_ml_ball_tracked.mp4"
MODEL_PATH = "ball_classifier_svm.xml"

MIN_RADIUS_FRACTION = 0.005
MAX_RADIUS_FRACTION = 0.035
MAX_TRAJECTORY_ERROR_FRACTION = 0.08

HUE_TOLERANCE = 20   # widened since the SVM will now help filter, not just the color range alone
SAT_TOLERANCE = 100
VAL_TOLERANCE = 100

FRAME_TO_SAMPLE = 50

# --- Load the trained SVM classifier ---
svm = cv2.ml.SVM_load(MODEL_PATH)
print(f"Loaded trained classifier from {MODEL_PATH}")

def extract_features(image):
    """Same feature extraction used during training — must match exactly."""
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

def classify_crop(frame, x, y, radius):
    half = 20
    y1, y2 = max(0, int(y) - half), int(y) + half
    x1, x2 = max(0, int(x) - half), int(x) + half
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return False
    feat = np.array([extract_features(crop)], dtype=np.float32)
    # Get raw decision score instead of hard classification
    score = svm.predict(feat, flags=cv2.ml.STAT_MODEL_RAW_OUTPUT)[1][0][0]
    # Negative score = leans toward "ball" class in OpenCV's SVM convention
    # Loosen the boundary: accept anything reasonably close to the decision line, not just strongly-confident positives
    return score < 0.3  # try adjusting this threshold up/down

cap = cv2.VideoCapture(INPUT_VIDEO)
if not cap.isOpened():
    print(f"ERROR: Could not open {INPUT_VIDEO}")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"Video resolution: {width}x{height}, FPS: {fps}")

min_radius = MIN_RADIUS_FRACTION * min(width, height)
max_radius = MAX_RADIUS_FRACTION * min(width, height)

# --- Step 1: click on the ball once to sample its color (still used for initial candidate finding) ---
cap.set(cv2.CAP_PROP_POS_FRAMES, FRAME_TO_SAMPLE)
ret, sample_frame = cap.read()
if not ret:
    print(f"Could not read frame {FRAME_TO_SAMPLE}.")
    exit()

sampled_hsv = []

def click_event(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        hsv_frame = cv2.cvtColor(sample_frame, cv2.COLOR_BGR2HSV)
        val = hsv_frame[y, x]
        sampled_hsv.append(val)
        print(f"Sampled ball color at ({x},{y}) -> HSV: {val}")

cv2.imshow("Click on the ball, then press any key", sample_frame)
cv2.setMouseCallback("Click on the ball, then press any key", click_event)
cv2.waitKey(0)
cv2.destroyAllWindows()

if not sampled_hsv:
    print("No color sampled — exiting.")
    exit()

sample = sampled_hsv[-1]
LOWER_COLOR = np.array([
    max(0, int(sample[0]) - HUE_TOLERANCE),
    max(0, int(sample[1]) - SAT_TOLERANCE),
    max(0, int(sample[2]) - VAL_TOLERANCE)
])
UPPER_COLOR = np.array([min(179, int(sample[0]) + HUE_TOLERANCE), 255, 255])
print(f"Derived color range: LOWER={LOWER_COLOR}, UPPER={UPPER_COLOR}")

cap.release()
cap = cv2.VideoCapture(INPUT_VIDEO)

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

backSub = cv2.createBackgroundSubtractorMOG2(history=30, varThreshold=40, detectShadows=False)

frame_number = 0
ball_positions = []

def predict_next_position(history, max_gap_frames=5):
    if len(history) < 2:
        return None
    (f1, x1, y1, _), (f2, x2, y2, _) = history[-2], history[-1]
    frame_gap = f2 - f1
    if frame_gap == 0 or frame_gap > max_gap_frames:
        return None
    vx = (x2 - x1) / frame_gap
    vy = (y2 - y1) / frame_gap
    return (x2 + vx, y2 + vy)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    fg_mask = backSub.apply(frame)
    _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    color_mask = cv2.inRange(hsv, LOWER_COLOR, UPPER_COLOR)

    combined_mask = cv2.bitwise_and(fg_mask, color_mask)
    combined_mask = cv2.erode(combined_mask, None, iterations=1)
    combined_mask = cv2.dilate(combined_mask, None, iterations=2)

    contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # --- Get candidate blobs (loosened rules — SVM will do the real filtering now) ---
    raw_candidates = []
    for contour in contours:
        ((x, y), radius) = cv2.minEnclosingCircle(contour)
        if not (min_radius < radius < max_radius):
            continue
        raw_candidates.append((x, y, radius))

    print(f"  (debug: {len(raw_candidates)} raw candidates before SVM)")

    candidates = []
    for (x, y, radius) in raw_candidates:
        if classify_crop(frame, x, y, radius):
            candidates.append((x, y, radius))

    print(f"  (debug: {len(candidates)} candidates AFTER SVM filtering)")

    chosen = None

    if candidates:
        if not ball_positions:
            chosen = candidates[0]
        else:
            predicted = predict_next_position(ball_positions)
            last_frame, last_x, last_y, _ = ball_positions[-1]
            frame_gap = frame_number - last_frame
            search_radius = (MAX_TRAJECTORY_ERROR_FRACTION * min(width, height)) * min(frame_gap, 10)

            if predicted is not None:
                px, py = predicted
            else:
                px, py = last_x, last_y

            best = None
            best_dist = None
            for (x, y, radius) in candidates:
                dist = np.sqrt((x - px) ** 2 + (y - py) ** 2)
                if dist <= search_radius and (best_dist is None or dist < best_dist):
                    best = (x, y, radius)
                    best_dist = dist
            chosen = best

    ball_found = False
    if chosen is not None:
        x, y, radius = chosen
        cv2.circle(frame, (int(x), int(y)), int(radius), (0, 0, 255), 3)
        cv2.circle(frame, (int(x), int(y)), 3, (255, 0, 0), -1)
        ball_positions.append((frame_number, x, y, radius))
        print(f"Frame {frame_number}: ball at x={x:.1f}, y={y:.1f}, radius={radius:.1f} (SVM-confirmed)")
        ball_found = True

    if not ball_found:
        print(f"Frame {frame_number}: no ball detected")

    out.write(frame)
    frame_number += 1

cap.release()
out.release()

print(f"\nDone. Ball detected in {len(ball_positions)} out of {frame_number} frames.")
print(f"Output video saved as: {OUTPUT_VIDEO}")