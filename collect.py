import cv2
import os
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

folder = "data/test" #folders name as text
os.makedirs(folder,exist_ok=True) #telling os to make folder, its ok if the name alr exists
labels = open(folder+"/labels.csv","w") #labels file, w means write

#holds the settings
options = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path="face_landmarker.task"))
finder = vision.FaceLandmarker.create_from_options(options) #loaded model from google
camera = cv2.VideoCapture(0) #opens webcam
count = 0 #how many frames
saved = 0 #how many saved

while saved < 200: #saving 1000 for the dataset
    ok, frame = camera.read()
    if not ok:
        break
    count = count + 1

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) #converting to RGB
    picture = mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
    result = finder.detect(picture)

    if result.face_landmarks and count % 3 == 0:
        lip = result.face_landmarks[0][13]
        small = cv2.resize(frame, (160, 120))
        name = str(saved) + ".png"
        cv2.imwrite(folder + "/" + name, small)
        labels.write(f"{name},{lip.x},{lip.y}\n")
        saved = saved + 1

    cv2.imshow("Collecting", frame)
    if cv2.waitKey(1) == ord("q"):
        break

labels.close()
camera.release()
cv2.destroyAllWindows()
print(saved)
