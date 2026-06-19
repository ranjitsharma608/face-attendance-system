import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)

def is_thumbs_up(hand_landmarks):
    landmarks = hand_landmarks.landmark

    thumb_is_up = (
        landmarks[mp_hands.HandLandmark.THUMB_TIP].y
        < landmarks[mp_hands.HandLandmark.THUMB_IP].y
        < landmarks[mp_hands.HandLandmark.THUMB_MCP].y
    )

    fingers_folded = all(
        landmarks[tip].y > landmarks[pip].y
        for tip, pip in (
            (mp_hands.HandLandmark.INDEX_FINGER_TIP, mp_hands.HandLandmark.INDEX_FINGER_PIP),
            (mp_hands.HandLandmark.MIDDLE_FINGER_TIP, mp_hands.HandLandmark.MIDDLE_FINGER_PIP),
            (mp_hands.HandLandmark.RING_FINGER_TIP, mp_hands.HandLandmark.RING_FINGER_PIP),
            (mp_hands.HandLandmark.PINKY_TIP, mp_hands.HandLandmark.PINKY_PIP),
        )
    )

    return thumb_is_up and fingers_folded


def detect_hand_status(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if not result.multi_hand_landmarks:
        return False, False

    return True, is_thumbs_up(result.multi_hand_landmarks[0])


def detect_hand(frame):
    hand_present, _ = detect_hand_status(frame)
    return hand_present