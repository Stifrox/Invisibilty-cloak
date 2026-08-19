"""
Fingertip Invisibility Field
------------------------------
Uses 4 tracked fingertips (index, middle, ring, pinky) to define a live
"invisibility field" shape. Wherever that shape currently overlaps the
video feed, the live pixels are replaced with a pre-captured clean
background -- making whatever is under the field appear to vanish.
Move your hand away and the field moves with it; live video reappears
immediately underneath (no permanent hole).

Controls:
  b - capture/recapture the clean background (do this with nothing in
      frame that you want to be able to hide -- an empty room/desk)
  f - toggle feather (soft edge) on/off
  q - quit

Dependencies:
  pip install opencv-python mediapipe
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import os
import urllib.request

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

FINGERTIP_IDS = [8, 12, 16, 20]  # index, middle, ring, pinky tips (MediaPipe)

# How much to expand the fingertip convex hull outward (pixels) so the field
# reads as a fuller blob rather than a thin polygon hugging the tips exactly.
HULL_PADDING = 45

# Feather (blur) kernel size for soft field edges. Must be odd.
FEATHER_KERNEL = 41

MAX_HANDS = 2
POINT_SMOOTHING = 0.7
HAND_HOLD_SECONDS = 0.25
DETECTION_CONFIDENCE = 0.5
TRACKING_CONFIDENCE = 0.5
PRESENCE_CONFIDENCE = 0.5

# Hand Landmarker model URL for MediaPipe Tasks fallback.
HAND_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def expand_hull(hull_points, center, padding):
    """Push each hull point outward from the shape's center by `padding` px."""
    expanded = []
    for p in hull_points:
        vec = p.astype(np.float32) - center
        dist = np.linalg.norm(vec)
        if dist < 1e-3:
            expanded.append(p)
            continue
        direction = vec / dist
        expanded.append(p + direction * padding)
    return np.array(expanded, dtype=np.int32)


def build_field_mask(frame_shape, fingertip_pts, padding, feather_kernel, feather_on):
    """Return a float32 HxWx1 mask (0..1) for the invisibility field."""
    h, w = frame_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    if len(fingertip_pts) < 3:
        # Not enough points for a hull (need at least 3) -- no field.
        return mask.astype(np.float32) / 255.0, None

    pts = np.array(fingertip_pts, dtype=np.float32)
    hull = cv2.convexHull(pts.astype(np.int32))
    hull_flat = hull.reshape(-1, 2)

    center = hull_flat.mean(axis=0)
    expanded = expand_hull(hull_flat.astype(np.float32), center, padding)
    expanded[:, 0] = np.clip(expanded[:, 0], 0, w - 1)
    expanded[:, 1] = np.clip(expanded[:, 1], 0, h - 1)

    cv2.fillConvexPoly(mask, expanded.astype(np.int32), 255)

    if feather_on:
        k = feather_kernel if feather_kernel % 2 == 1 else feather_kernel + 1
        mask = cv2.GaussianBlur(mask, (k, k), 0)

    return mask.astype(np.float32) / 255.0, expanded


def build_two_hand_points(all_hands_fingertips):
    """
    Build an ordered 8-point contour from two hands (4 fingertips each):
    left hand from left->right, then right hand from right->left.
    """
    if len(all_hands_fingertips) < 2:
        return []

    hands_sorted = sorted(all_hands_fingertips, key=lambda pts: np.mean([p[0] for p in pts]))
    left_pts = sorted(hands_sorted[0], key=lambda p: p[0])
    right_pts = sorted(hands_sorted[1], key=lambda p: p[0], reverse=True)
    return left_pts + right_pts


def smooth_points(prev_pts, new_pts, alpha):
    """EMA smoothing for per-finger points to reduce jitter."""
    if prev_pts is None or len(prev_pts) != len(new_pts):
        return list(new_pts)

    smoothed = []
    for (px, py), (nx, ny) in zip(prev_pts, new_pts):
        sx = alpha * px + (1.0 - alpha) * nx
        sy = alpha * py + (1.0 - alpha) * ny
        smoothed.append((sx, sy))
    return smoothed


def mirror_handedness_label(label):
    """
    Frame is mirrored for display, so swap MediaPipe handedness labels
    to match on-screen left/right.
    """
    if label == "Left":
        return "Right"
    if label == "Right":
        return "Left"
    return label


def update_hand_track(tracked_hands, label, points, now_ts):
    """Update one tracked hand with smoothing and timestamp."""
    prev_pts = tracked_hands[label]["pts"]
    tracked_hands[label]["pts"] = smooth_points(prev_pts, points, POINT_SMOOTHING)
    tracked_hands[label]["last_seen"] = now_ts


def expire_stale_tracks(tracked_hands, now_ts):
    """Drop hand tracks after a short grace period if detection is lost."""
    for label in ("Left", "Right"):
        last_seen = tracked_hands[label]["last_seen"]
        if tracked_hands[label]["pts"] is None:
            continue
        if (now_ts - last_seen) > HAND_HOLD_SECONDS:
            tracked_hands[label]["pts"] = None


def ensure_hand_landmarker_model():
    """Return a local path to hand_landmarker.task, downloading if needed."""
    model_path = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
    if os.path.exists(model_path):
        return model_path

    print("Downloading MediaPipe hand model (first run only)...")
    urllib.request.urlretrieve(HAND_LANDMARKER_MODEL_URL, model_path)
    print("Model downloaded:", model_path)
    return model_path


def create_hand_backend():
    """
    Create a hand landmark backend.
    Returns a tuple: (backend_name, detector_object).
    backend_name is "solutions" or "tasks".
    """
    if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
        mp_hands = mp.solutions.hands
        return "solutions", mp_hands.Hands(
            model_complexity=1,
            max_num_hands=MAX_HANDS,
            min_detection_confidence=DETECTION_CONFIDENCE,
            min_tracking_confidence=TRACKING_CONFIDENCE,
        )

    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    model_path = ensure_hand_landmarker_model()
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=MAX_HANDS,
        min_hand_detection_confidence=DETECTION_CONFIDENCE,
        min_hand_presence_confidence=PRESENCE_CONFIDENCE,
        min_tracking_confidence=TRACKING_CONFIDENCE,
    )
    return "tasks", vision.HandLandmarker.create_from_options(options)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam. Check your camera index/permissions.")
        return

    background = None
    feather_on = True

    try:
        backend_name, hand_detector = create_hand_backend()
        print(f"Using MediaPipe backend: {backend_name}")
    except Exception as exc:
        cap.release()
        print("Failed to initialize MediaPipe hand tracking.")
        print(exc)
        return

    try:

        prev_time = time.time()
        tracked_hands = {
            "Left": {"pts": None, "last_seen": 0.0},
            "Right": {"pts": None, "last_seen": 0.0},
        }

        while True:
            ok, frame = cap.read()
            if not ok:
                print("Failed to read frame from webcam.")
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            if background is None or background.shape[:2] != (h, w):
                # No background captured yet -- prompt the user, show live feed.
                display = frame.copy()
                cv2.putText(display, "Press 'b' to capture clean background",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 0, 255), 2)
                cv2.imshow("Invisibility Field", display)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("b"):
                    background = frame.copy()
                    print("Background captured.")
                elif key == ord("q"):
                    break
                continue

            output = frame.copy()
            now_ts = time.time()
            observed = {}
            unknown_hands = []

            if backend_name == "solutions":
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hand_detector.process(rgb)
                if results.multi_hand_landmarks:
                    for i, hand_landmarks in enumerate(results.multi_hand_landmarks[:MAX_HANDS]):
                        hand_pts = []
                        for idx in FINGERTIP_IDS:
                            lm = hand_landmarks.landmark[idx]
                            hand_pts.append((lm.x * w, lm.y * h))

                        label = "Unknown"
                        score = 0.0
                        if results.multi_handedness and i < len(results.multi_handedness):
                            cls = results.multi_handedness[i].classification[0]
                            label = mirror_handedness_label(cls.label)
                            score = float(cls.score)

                        if label in ("Left", "Right"):
                            if (label not in observed) or (score > observed[label][1]):
                                observed[label] = (hand_pts, score)
                        else:
                            unknown_hands.append(hand_pts)
            else:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = int(time.perf_counter() * 1000)
                result = hand_detector.detect_for_video(mp_image, timestamp_ms)
                if result.hand_landmarks:
                    for i, hand_landmarks in enumerate(result.hand_landmarks[:MAX_HANDS]):
                        hand_pts = []
                        for idx in FINGERTIP_IDS:
                            lm = hand_landmarks[idx]
                            hand_pts.append((lm.x * w, lm.y * h))

                        label = "Unknown"
                        score = 0.0
                        if result.handedness and i < len(result.handedness) and result.handedness[i]:
                            cls = result.handedness[i][0]
                            label = mirror_handedness_label(cls.category_name)
                            score = float(cls.score)

                        if label in ("Left", "Right"):
                            if (label not in observed) or (score > observed[label][1]):
                                observed[label] = (hand_pts, score)
                        else:
                            unknown_hands.append(hand_pts)

            missing_labels = [label for label in ("Left", "Right") if label not in observed]
            if missing_labels and unknown_hands:
                unknown_hands = sorted(unknown_hands, key=lambda pts: np.mean([p[0] for p in pts]))
                for label in missing_labels:
                    if not unknown_hands:
                        break
                    if label == "Left":
                        observed[label] = (unknown_hands.pop(0), 0.0)
                    else:
                        observed[label] = (unknown_hands.pop(-1), 0.0)

            for label in ("Left", "Right"):
                if label in observed:
                    update_hand_track(tracked_hands, label, observed[label][0], now_ts)

            expire_stale_tracks(tracked_hands, now_ts)

            all_hands_fingertips = [
                tracked_hands["Left"]["pts"],
                tracked_hands["Right"]["pts"],
            ]
            all_hands_fingertips = [pts for pts in all_hands_fingertips if pts is not None]

            if tracked_hands["Left"]["pts"] is not None and tracked_hands["Right"]["pts"] is not None:
                mask_points = build_two_hand_points([
                    tracked_hands["Left"]["pts"],
                    tracked_hands["Right"]["pts"],
                ])
            else:
                mask_points = []

            if not mask_points and all_hands_fingertips:
                # Fallback: if only one hand is visible, still allow local masking.
                mask_points = all_hands_fingertips[0]

            if mask_points:
                mask, _ = build_field_mask(
                    frame.shape, mask_points, HULL_PADDING,
                    FEATHER_KERNEL, feather_on
                )
                mask_3c = mask[:, :, None]  # broadcast to 3 channels

                output = (frame.astype(np.float32) * (1 - mask_3c) +
                          background.astype(np.float32) * mask_3c).astype(np.uint8)

            if len(all_hands_fingertips) < 2:
                cv2.putText(output, "Show both hands for full 8-point field",
                            (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (0, 170, 255), 2)

            # HUD
            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            cv2.putText(output, f"FPS: {fps:.0f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            cv2.putText(output,
                        "b: recapture bg   f: feather=%s   q: quit" %
                        ("on" if feather_on else "off"),
                        (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (200, 200, 200), 1)

            cv2.imshow("Invisibility Field", output)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("b"):
                background = frame.copy()
                print("Background recaptured.")
            elif key == ord("f"):
                feather_on = not feather_on

    finally:
        close_fn = getattr(hand_detector, "close", None)
        if callable(close_fn):
            close_fn()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()