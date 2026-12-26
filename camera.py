import cv2
import time

camera = cv2.VideoCapture(0) #video capture from camera 0 (webcam)
count = 0 #num of frames
start = time.perf_counter() #starting time

while True: #inf loop until exit
    ok, frame = camera.read() #ok is whether a frame was taken, frame is the frame itself
    if not ok: #if no frame, exit the loop
        break
    crop = frame[200:300, 250:400] #crop the frame to just a small area, around the mouth
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) #no color needed, convert to gray

    count = count + 1 #increase frame count by 1
    cv2.imshow("My camera", gray) #shows the frame in a window, with title My Camera
    key = cv2.waitKey(1) #key is the key entered in the frame
    if key == ord("q"): #if q then break
        break;

seconds = time.perf_counter() - start #total seconds is seconds at the end vs starting
camera.release() #release camera
cv2.destroyAllWindows() #remove the window
print(count / seconds) #fps
