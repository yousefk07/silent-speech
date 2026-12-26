import cv2
import torch

W1,W2 = torch.load("data/mouth.pt")
camera = cv2.VideoCapture(0)

while True:
    ok,frame = camera.read()
    if not ok:
        break

    small = cv2.resize(frame,(160,120))
    gray = cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
    flat = torch.tensor(gray).float().view(-1,120*160)/255

    with torch.no_grad():
        guess = torch.tanh(flat@W1)@W2

    x = int(guess[0][0] * 640)
    y = int(guess[0][1] * 480)
    cv2.circle(frame, (x, y), 8, (0, 0, 255), -1)

    cv2.imshow("My model", frame)
    if cv2.waitKey(1) == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
