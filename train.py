import cv2
import numpy as np
import torch

#load takes the folder, and makes two lists: one is the images in grayscale and the other is the result
def load(folder):
    pictures = []
    answers = []

    for line in open(folder+"/labels.csv"):
        name, x, y = line.split(",")
        picture = cv2.imread(folder+"/"+name,cv2.IMREAD_GRAYSCALE)
        pictures.append(picture)
        answers.append([float(x),float(y)])

    X = torch.tensor(np.array(pictures)).float() / 255
    X = X.unsqueeze(1)
    Y = torch.tensor(answers)
    return X, Y

X,Y = load("data/train")
X_Test,Y_Test = load("data/test")

n_hidden = 200 #detectors
W1 = torch.randn((120*160, n_hidden)) * 0.01
W2 = torch.randn((n_hidden,2))*0.01
batch_size=32
lr = 0.01  #learning rate

for p in (W1,W2):
    p.requires_grad = True

for step in range(5000):
    ix = torch.randint(0,len(X),(batch_size,)) #picks 32 random numbers from 0 to 999, stored in ix (indexes)\
    flat = X[ix].view(-1,120*160) #takes each image (X at index ix) and flattens it, 32 by 19200
    #FLAT IS 32 BY 19200, w1 is 19200 by 200, h is 32 by 200 (200 detectors per image in batch)
    h = torch.tanh(flat @ W1) #tanh makes it between -1 and 1
    guess = h @ W2 #32 by 200 @ 200 by 2 is 32 by 2, per image the x and y of where my mouth is
    #loss = guess - answer
    loss = ((guess -Y[ix]) ** 2).mean() #squaring to make everything positive, then take the average
    #this is MSE loss (mean squared error)

    for q in (W1,W2):
        q.grad = None
    loss.backward()

    #nudging
    W1.data -= lr * W1.grad
    W2.data -= lr * W2.grad

    if step % 500 == 0:
        print(step, loss.item())


def pixels_off(X, Y):
    with torch.no_grad():
        flat = X.view(-1, 120 * 160)
        guess = torch.tanh(flat @ W1) @ W2
        miss = (guess - Y) * torch.tensor([640, 480])
        distance = (miss ** 2).sum(1).sqrt()
        return distance.mean().item()

print("train pixels off:", pixels_off(X, Y))
print("test pixels off: ", pixels_off(X_Test, Y_Test))

torch.save((W1, W2), "data/mouth.pt")
