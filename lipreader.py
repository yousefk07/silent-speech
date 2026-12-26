import numpy as np
import torch

colors = ["blue","green","red","white"]
#train_speakers = ["s1","s2","s3","s5","s6","s7","s8","s9","s10","s11","s12","s13"]
train_speakers = ["s1","s2","s3","s5","s6","s7"]
Xs = []
Ys = []

def load(speaker):
    data = np.load("data/"+speaker+".npz")
    X = torch.tensor(data["X"]).float()/255
    X = X - X.mean(1, keepdim=True)
    Y = []
    for word in data["Y"]:
        Y.append(colors.index(word))
    return X, torch.tensor(Y)

for speaker in train_speakers:
    a,b = load(speaker)
    Xs.append(a)
    Ys.append(b)

X_test,Y_test=load("s4")
X = torch.cat(Xs)
Y = torch.cat(Ys)

n_hidden = 200
lr = 0.1
W1 = torch.randn((12*40*60, n_hidden)) * 0.01 #12*40*60 by 200
W2 = torch.randn((n_hidden,4)) * 0.01 #200 by 4
for p in (W1,W2):
    p.requires_grad=True

for step in range(20000):
    ix = torch.randint(0,len(X),(32,))
    flat = X[ix].view(-1,12*40*60) #32 by 12*40*60
    h = torch.tanh(flat@W1)#32 by 200 (32 clips 200 detectors each)
    scores = h@W2 #32 by 4, probability of each color being said per video
    counts = scores.exp()
    P = counts/counts.sum(1,keepdim=True)
    loss = -torch.log(P[torch.arange(32),Y[ix]]).mean()

    W1.grad = None
    W2.grad = None
    loss.backward()
    W1.data -= lr*W1.grad
    W2.data -= lr*W2.grad

    if step%2000==0:
        print(step,loss.item())

def accuracy(X, Y):
    with torch.no_grad():
        flat = X.view(-1,12*40*60)
        scores = torch.tanh(flat@W1)@W2
        guess = scores.argmax(1)
        return (guess == Y).float().mean().item()

print("train accuracy", accuracy(X, Y))
print("test accuracy ", accuracy(X_test, Y_test))
torch.save((W1,W2),"data/lips.pt")