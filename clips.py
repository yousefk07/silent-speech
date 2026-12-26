import cv2
import os
import glob
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

options = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path="face_landmarker.task"))
finder = vision.FaceLandmarker.create_from_options(options)

def make_clip(speaker,name):
    path = glob.glob("data/grid/alignments/alignments/*/" + name + ".align")[0]
    colors = ["blue","green","red","white"]

    for line in open(path):
        start, end, word = line.split()
        if word in colors:
            middle = int((int(start)+int(end))/2000)
            color = word
        
    video = cv2.VideoCapture("data/grid/video/" +speaker +"/"+ name + ".mpg")

    clip = []

    for i in range(75):
        ok, frame = video.read()
        if i >= middle -6 and i < middle + 6:
            if not ok:
                return None, None
            rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            picture = mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
            result = finder.detect(picture)
            if not result.face_landmarks:
                return None, None
            lip = result.face_landmarks[0][13]
            x = int(lip.x*360)
            y = int(lip.y*288)
            crop = frame[y-20:y+20,x-30:x+30]

            gray = cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
            clip.append(gray)

    clip = np.array(clip)
    return clip, color

for speaker in ["s5","s6","s7","s8","s9","s10","s11","s12","s13","s14"]:
    X = []
    Y = []
    files = os.listdir("data/grid/video/"+speaker)
    for file in files:
        if not file.endswith(".mpg"):
            continue
        name = file.replace(".mpg","")
        clip, color = make_clip(speaker,name)
        if clip is None:
            continue
        X.append(clip)
        Y.append(color)
    X = np.array(X)
    np.savez("data/"+speaker+".npz",X=X,Y=Y)
    print(speaker, X.shape)
        