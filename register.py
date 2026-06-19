import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import cv2
import csv
from datetime import datetime, timedelta
from deepface import DeepFace

try:
    from hand_utils import detect_hand_status
except Exception:
    def detect_hand_status(frame):
        return False, False

CSV_FILE = "attendance.csv"
FACES_DIR = "faces"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
active_users = {}
face_detector = cv2.CascadeClassifier(
    os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
)


def ensure_attendance_file():
    if os.path.exists(CSV_FILE):
        return

    with open(CSV_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["name", "date", "time"])


def load_known_faces():
    if not os.path.isdir(FACES_DIR):
        os.makedirs(FACES_DIR, exist_ok=True)
        print(f"'{FACES_DIR}' folder ban gaya.")
        return []

    faces = []
    for filename in os.listdir(FACES_DIR):
        if filename.lower().endswith(IMAGE_EXTENSIONS):
            name = os.path.splitext(filename)[0]
            faces.append((name, os.path.join(FACES_DIR, filename)))

    return faces


def clean_name(name):
    safe_name = "".join(char for char in name.strip() if char.isalnum() or char in (" ", "_", "-"))
    return safe_name.replace(" ", "_")


def get_face_crop(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))

    if len(faces) == 0:
        return None, None

    x, y, width, height = max(faces, key=lambda face: face[2] * face[3])
    padding = 30
    top = max(y - padding, 0)
    left = max(x - padding, 0)
    bottom = min(y + height + padding, frame.shape[0])
    right = min(x + width + padding, frame.shape[1])
    return frame[top:bottom, left:right], (x, y, width, height)


def capture_real_face(camera):
    os.makedirs(FACES_DIR, exist_ok=True)

    raw_name = input("Jiska attendance register karna hai uska naam likhein: ")
    name = clean_name(raw_name)

    if not name:
        print("Naam blank hai, registration skip ho gaya.")
        return None

    print("Camera me face seedha rakhein. Photo save karne ke liye 'c' dabayein, cancel ke liye 'q'.")

    while True:
        ok, frame = camera.read()
        if not ok:
            print("Camera frame read nahi ho pa raha.")
            return None

        face_crop, face_box = get_face_crop(frame)
        preview = frame.copy()

        if face_box:
            x, y, width, height = face_box
            cv2.rectangle(preview, (x, y), (x + width, y + height), (0, 255, 0), 2)
            message = "Face detected - press c"
            color = (0, 255, 0)
        else:
            message = "Face not detected - press c to save full image"
            color = (0, 255, 255)

        cv2.putText(preview, message, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.imshow("Register Face", preview)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("c"):
            image_to_save = face_crop if face_crop is not None else frame
            image_path = os.path.join(FACES_DIR, f"{name}.jpg")
            cv2.imwrite(image_path, image_to_save)
            cv2.destroyWindow("Register Face")
            print(f"Photo save ho gayi: {image_path}")
            return name

        if key == ord("q"):
            cv2.destroyWindow("Register Face")
            print("Registration cancel ho gaya.")
            return None


def mark_attendance(name):
    now = datetime.now()
    last_seen = active_users.get(name)

    if last_seen and now - last_seen < timedelta(minutes=5):
        return False

    active_users[name] = now
    with open(CSV_FILE, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([name, now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")])

    return True


def draw_text(frame, text, y, color=(0, 255, 0), scale=0.75):
    cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def recognize_face(frame, known_faces):
    for name, image_path in known_faces:
        try:
            result = DeepFace.verify(
                img1_path=frame,
                img2_path=image_path,
                enforce_detection=False,
                detector_backend="opencv",
                silent=True,
            )
        except Exception:
            continue

        if result.get("verified"):
            return name

    return None


def main():
    ensure_attendance_file()
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("Camera open nahi ho pa raha. Webcam permission/connection check karein.")
        return

    known_faces = load_known_faces()

    if not known_faces:
        print("Koi user registered nahi hai. Pehle 'n' press karke new user add karein.")

    print("Attendance camera start ho gaya.")
    print("n = new user, hand = attendance ready, thumbs-up = confirm, s = CSV save, q = exit")

    frame_count = 0
    current_name = None
    pending_name = None
    save_ready = False
    message = "Press n for new user"

    while True:
        ok, frame = camera.read()
        if not ok:
            print("Camera frame read nahi ho pa raha.")
            break

        frame_count += 1
        hand_present, thumbs_up = detect_hand_status(frame)

        if known_faces and frame_count % 20 == 0:
            current_name = recognize_face(frame, known_faces)

        if current_name and hand_present and not thumbs_up:
            pending_name = current_name
            message = f"{current_name}: hand detected, show thumbs-up"

        if current_name and thumbs_up:
            pending_name = current_name
            save_ready = True
            message = f"{current_name}: confirmed, press s to save"

        status = f"User: {current_name}" if current_name else "User: Unknown"
        if hand_present:
            status += " | Thumbs up" if thumbs_up else " | Hand detected"

        draw_text(frame, status, 40)
        draw_text(frame, message, 75, (0, 255, 255), 0.65)
        draw_text(frame, "n:new user  s:save  q:exit", 110, (255, 255, 255), 0.6)
        cv2.imshow("Attendance", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("n"):
            cv2.destroyWindow("Attendance")
            saved_name = capture_real_face(camera)
            known_faces = load_known_faces()
            current_name = saved_name or current_name
            pending_name = None
            save_ready = False
            message = "New user saved" if saved_name else "New user cancelled"

        if key == ord("s"):
            if save_ready and pending_name:
                if mark_attendance(pending_name):
                    message = f"Attendance saved: {pending_name}"
                    print(message)
                else:
                    message = f"{pending_name}: already saved recently"
                    print(message)
                save_ready = False
                pending_name = None
            else:
                message = "Pehle face + thumbs-up confirm karein"

        if key == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

