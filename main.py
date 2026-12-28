
import cv2
import mediapipe as mp
import time
from collections import deque
import numpy as np
import media_controller as media


# Calculate angle between three landmarks
def calculate_angle(a, b, c):

    A = np.array([a.x, a.y, a.z])
    B = np.array([b.x, b.y, b.z])
    C = np.array([c.x, c.y, c.z])

    BA = A - B
    BC = C - B

    denominator = np.linalg.norm(BA) * np.linalg.norm(BC)

    if denominator < 1e-8:
        return 0.0

    cosine_angle = np.dot(BA, BC) / denominator

    angle = np.degrees(
        np.arccos(np.clip(cosine_angle, -1.0, 1.0))
    )

    return angle


# Determine which fingers are extended
def detect_fingers(hand):

    # Individual finger thresholds
    index_threshold = 145
    middle_threshold = 145
    ring_threshold = 170
    pinky_threshold = 165

    # Calculate finger angles
    index_angle = calculate_angle(
        hand[5], hand[6], hand[8]
    )

    middle_angle = calculate_angle(
        hand[9], hand[10], hand[12]
    )

    ring_angle = calculate_angle(
        hand[13], hand[14], hand[16]
    )

    pinky_angle = calculate_angle(
        hand[17], hand[18], hand[20]
    )

    # Determine finger states
    index = index_angle > index_threshold
    middle = middle_angle > middle_threshold
    ring = ring_angle > ring_threshold
    pinky = pinky_angle > pinky_threshold

    return index, middle, ring, pinky


# Machine learning model settings
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

detector = HandLandmarker.create_from_options(options)


# Initialize webcam
camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
camera.set(cv2.CAP_PROP_FPS, 60)

if not camera.isOpened():
    print("Error: Could not open camera.")
    detector.close()
    exit()

start_time = time.monotonic()


# Gesture detection parameters
swipe_threshold = 0.12
swipe_window = 0.5
cooldown = 1.4
grace_period = 0.15

# Store previous finger positions
position_history = deque()

# Gesture timing
last_gesture_time = float("-inf")
last_valid_time = float("-inf")

# Display command
command = ""

# FPS calculation
previous_frame_time = time.monotonic()
fps = 0


# Main processing loop
while True:

    # Capture camera frame
    success, frame = camera.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    # Convert BGR image to RGB
    rgb_frame = cv2.cvtColor(
        frame, cv2.COLOR_BGR2RGB
    )

    # Convert image into MediaPipe format
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    # Calculate timestamp in milliseconds
    timestamp = int(
        (time.monotonic() - start_time) * 1000
    )

    # Run machine learning model
    result = detector.detect_for_video(
        mp_image, timestamp
    )

    # Get image dimensions
    height, width, _ = frame.shape

    # Current time in seconds
    current_time = time.monotonic()

    # Clear history if no hand is detected
    if not result.hand_landmarks:

        if current_time - last_valid_time > grace_period:
            position_history.clear()

    # Process detected hand
    for hand, world_hand in zip(
        result.hand_landmarks,
        result.hand_world_landmarks
    ):

        # Determine which fingers are extended
        index, middle, ring, pinky = detect_fingers(
            world_hand
        )

        # Detect two-finger gesture
        two_fingers = (
            index and middle and not ring and not pinky
        )

        # Motion detection

        if current_time - last_gesture_time < cooldown:

            # Ignore all movement during cooldown
            position_history.clear()

        elif two_fingers:

            # Reset history if tracking was lost too long
            if current_time - last_valid_time > grace_period:
                position_history.clear()

            # Update last valid detection time
            last_valid_time = current_time

            # Average horizontal fingertip position
            x_avg = (hand[8].x + hand[12].x) / 2

            # Store position and timestamp
            position_history.append(
                (current_time, x_avg)
            )

            # Remove old position samples
            while position_history and (
                current_time - position_history[0][0]
                > swipe_window
            ):
                position_history.popleft()

            # Calculate horizontal displacement
            if len(position_history) > 1:

                old_x = position_history[0][1]
                displacement = x_avg - old_x

                # Right swipe
                if displacement > swipe_threshold:

                    command = "SKIP SONG"
                    print(command)

                    media.next_song()

                    last_gesture_time = time.monotonic()
                    position_history.clear()

                # Left swipe
                elif displacement < -swipe_threshold:

                    command = "PREVIOUS SONG"
                    print(command)

                    media.previous_song()

                    last_gesture_time = time.monotonic()
                    position_history.clear()

        else:

            # Allow temporary loss of gesture recognition
            if current_time - last_valid_time > grace_period:
                position_history.clear()

        # Determine gesture status and color
        if two_fingers:

            status = "Two Fingers Detected"
            color = (0, 255, 0)

        else:

            status = "No Gesture"
            color = (0, 0, 255)

        # Display gesture status
        cv2.putText(
            frame,
            status,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            2
        )

        # Draw hand landmarks
        for landmark in hand:

            x = int(landmark.x * width)
            y = int(landmark.y * height)

            cv2.circle(
                frame, (x, y), 5, color, -1
            )

    # Calculate remaining cooldown
    remaining_cooldown = cooldown - (
        time.monotonic() - last_gesture_time
    )

    # Display most recent command during cooldown
    if remaining_cooldown > 0:

        cv2.putText(
            frame,
            command,
            (20, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 0),
            2
        )

    # Calculate actual processing frame rate
    frame_time = time.monotonic()
    dt = frame_time - previous_frame_time

    if dt > 0:
        fps = 0.9 * fps + 0.1 * (1 / dt)

    previous_frame_time = frame_time

    # Display FPS
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (20, 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # Display cooldown countdown
    if remaining_cooldown > 0:

        cv2.putText(
            frame,
            f"Cooldown: {remaining_cooldown:.1f}s",
            (20, 170),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 165, 255),
            2
        )

    else:

        cv2.putText(
            frame,
            "READY",
            (20, 170),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    # Display video
    cv2.imshow("GesturePlay", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# Release resources
detector.close()
camera.release()
cv2.destroyAllWindows()
