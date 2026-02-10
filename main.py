import cv2
import tkinter as tk
from threading import Thread
import sys

# Load face detection model
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

cap = None
camera_running = False

def start_camera():
    global cap, camera_running
    if camera_running:
        return
    cap = cv2.VideoCapture(0)
    camera_running = True
    Thread(target=face_detection, daemon=True).start()

def exit_app():
    global cap, camera_running
    camera_running = False
    if cap:
        cap.release()
    cv2.destroyAllWindows()
    app.destroy()
    sys.exit()

def face_detection():
    global cap, camera_running
    while camera_running:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 3)
            cv2.putText(frame, 'Face Found', (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.putText(frame, f'Faces: {len(faces)}',
                    (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255, 0, 0),
                    2)

        cv2.imshow("AI Face Detection Project", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            exit_app()
            break

# ================= FRONTEND =================

app = tk.Tk()
app.title("AI Face Detection System")
app.geometry("350x260")
app.resizable(False, False)

tk.Label(
    app,
    text="AI Face Detection",
    font=("Arial", 18, "bold")
).pack(pady=25)

tk.Button(
    app,
    text="Start Camera",
    width=22,
    height=2,
    command=start_camera
).pack(pady=10)

tk.Button(
    app,
    text="EXIT",
    width=22,
    height=2,
    bg="red",
    fg="white",
    command=exit_app
).pack(pady=10)

app.mainloop()
