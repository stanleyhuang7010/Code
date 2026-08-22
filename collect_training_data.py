import cv2
import os

INPUT_VIDEO = "INPUT_VIDEO.mp4"
POSITIVE_FOLDER = "training_data/ball"
NEGATIVE_FOLDER = "training_data/not_ball"

os.makedirs(POSITIVE_FOLDER, exist_ok=True)
os.makedirs(NEGATIVE_FOLDER, exist_ok=True)

CROP_SIZE = 40  # size of the square crop saved around each click

cap = cv2.VideoCapture(INPUT_VIDEO)
frame_number = 0
import glob
pos_count = len(glob.glob(os.path.join(POSITIVE_FOLDER, "*.jpg")))
neg_count = len(glob.glob(os.path.join(NEGATIVE_FOLDER, "*.jpg")))
print(f"Resuming from {pos_count} existing ball examples, {neg_count} existing not-ball examples")

current_frame = None

def click_event(event, x, y, flags, param):
    global pos_count, neg_count, current_frame
    half = CROP_SIZE // 2
    if event == cv2.EVENT_LBUTTONDOWN:  # left click = BALL
        crop = current_frame[max(0,y-half):y+half, max(0,x-half):x+half]
        if crop.size > 0:
            path = os.path.join(POSITIVE_FOLDER, f"ball_{pos_count}.jpg")
            cv2.imwrite(path, crop)
            pos_count += 1
            print(f"Saved BALL example #{pos_count}")
    elif event == cv2.EVENT_RBUTTONDOWN:  # right click = NOT ball
        crop = current_frame[max(0,y-half):y+half, max(0,x-half):x+half]
        if crop.size > 0:
            path = os.path.join(NEGATIVE_FOLDER, f"not_ball_{neg_count}.jpg")
            cv2.imwrite(path, crop)
            neg_count += 1
            print(f"Saved NOT-BALL example #{neg_count}")

cv2.namedWindow("Left-click=BALL, Right-click=NOT BALL, 'n'=next frame, 'q'=quit")
cv2.setMouseCallback("Left-click=BALL, Right-click=NOT BALL, 'n'=next frame, 'q'=quit", click_event)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    current_frame = frame.copy()
    cv2.imshow("Left-click=BALL, Right-click=NOT BALL, 'n'=next frame, 'q'=quit", frame)

    while True:
        key = cv2.waitKey(0) & 0xFF
        if key == ord('n'):
            break
        elif key == ord('q'):
            cap.release()
            cv2.destroyAllWindows()
            print(f"\nTotal collected: {pos_count} ball examples, {neg_count} not-ball examples")
            exit()
    frame_number += 1

cap.release()
cv2.destroyAllWindows()
print(f"\nTotal collected: {pos_count} ball examples, {neg_count} not-ball examples")