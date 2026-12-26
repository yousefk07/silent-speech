import cv2
import numpy as np
import torch
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

options = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path="face_landmarker.task"))
finder = vision.FaceLandmarker.create_from_options(options)

colors = ["blue","green","red","white"]
W1,W2 = torch.load("data/lips.pt")
camera = cv2.VideoCapture(0)
clip = []
text = "Mouth a Colour, then SPACE"

while True:
    ok, frame = camera.read()
    if not ok:
        break
    
    rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    picture = mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
    result = finder.detect(picture)

    if result.face_landmarks:
        face = result.face_landmarks[0]
        x = int(face[13].x*640)
        y = int(face[13].y * 480)
        eyes = abs(face[263].x - face[33].x) * 640
        a = int(eyes * 0.36)
        b = int(a * 2 / 3)
        crop = frame[y-b:y+b, x-a:x+a]
        if crop.size > 0:
            small = cv2.resize(crop, (60, 40))
            clip.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
            clip = clip[-12:]

    key = cv2.waitKey(1)
    if key == ord("q"):
        break
    if key == ord(" ") and len(clip) == 12:
        X = torch.tensor(np.array(clip)).float() / 255
        X = X - X.mean(0, keepdim=True)
        with torch.no_grad():
            scores = torch.tanh(X.view(-1, 12*40*60) @ W1) @ W2
        P = scores.exp() / scores.exp().sum()
        best = P.argmax().item()
        text = colors[best] + " " + str(int(P[0][best] * 100)) + "%"

    cv2.putText(frame, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Lip reader", frame)

camera.release()
cv2.destroyAllWindows()