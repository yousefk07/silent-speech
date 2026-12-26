# Silent Speech

A neural network that reads lips. It watches 12 frames of a mouth, with no sound, and predicts which of four words was said: **blue, green, red or white**.

The network and its training loop are written by hand in PyTorch: two weight matrices, a `tanh`, softmax, cross-entropy and plain gradient descent. No `nn.Module`, no built-in optimizers.

## Results

Trained on 6 people from the [GRID corpus](https://zenodo.org/records/3625687), then tested on people the model had never seen. Random guessing scores 25%.

| Speakers | Role | Accuracy |
|---|---|---|
| s1, s2, s3, s5, s6, s7 | Training | 100% |
| s4 | Validation (used while choosing settings) | 76.9% |
| **s8, s9, s10** | **Final test (2,895 clips)** | **68.9%** |

Accuracy varies a lot from person to person: 92.6% on s8, 70.7% on s10 and 45.8% on s9. The gap between training and test accuracy shows the model overfits to the people it trained on.

On the final test, the most common mistake was reading "green" as "red":

| Said ↓ / Predicted → | blue | green | red | white |
|---|---|---|---|---|
| **blue** | 611 | 12 | 19 | 84 |
| **green** | 75 | 391 | 197 | 63 |
| **red** | 49 | 92 | 460 | 122 |
| **white** | 48 | 2 | 138 | 532 |

## How it works

```
video + word timings
  -> 12 frames centred on the word
  -> 60x40 grayscale crop around the lips
  -> subtract the clip's average frame, leaving only movement
  -> 28,800 inputs -> 200 tanh units -> 4 scores
```

- **Splitting by person.** Test speakers never appear in training, so the score measures reading a stranger's lips, not recognising a familiar face.
- **Movement only.** An earlier version subtracted only the average brightness. In a simulated test, light from one side made it give the same answer for most clips. Subtracting the average frame removes anything that stays still, including steady shadows.

## Warm-up: finding the mouth

Before reading lips, I trained a smaller network to find them. It takes a 160x120 webcam frame and predicts the mouth's x, y position. It learned from 1,000 frames of my own webcam video, labelled automatically with MediaPipe.

| | Average error (640x480 frame) |
|---|---|
| Always guessing the average position | 150 px |
| My network, on a separately recorded test set | **57 px** |

The lip reader uses MediaPipe's face tracker for cropping, because it is more precise and works on other people.

## Files

| File | What it does |
|---|---|
| `camera.py` | Webcam test |
| `collect.py` | Records webcam frames and mouth positions |
| `train.py` | Trains the mouth finder |
| `live.py` | Runs the mouth finder on the webcam |
| `clips.py` | Cuts GRID videos into 12-frame mouth clips |
| `lipreader.py` | Trains and tests the lip reader |
| `live_lips.py` | Runs the lip reader on the webcam (experimental) |

## Running it

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
curl.exe -o face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

1. Download `alignments.zip` and the speaker zips from [GRID](https://zenodo.org/records/3625687). Unzip the videos into `data/grid/video/` and the alignments into `data/grid/alignments/`.
2. Set the speaker list at the bottom of `clips.py` to the speakers you downloaded, then run it.
3. Run `lipreader.py` to train the model and save it to `data/lips.pt`.
4. Run `live_lips.py`, mouth a colour, and press SPACE as you finish.

In the GRID download, some speakers' alignment files are in another speaker's folder, so `clips.py` finds them by file name instead.

## Limitations and next steps

- It knows four words, and it needs to be told when a word was said.
- It learned from people speaking aloud in a studio. Webcam accuracy on silently mouthed words has not been measured yet.
- Next: fine-tune on my own recordings, add more GRID words, and show predictions on an Arduino display.

## Data

M. Cooke, J. Barker, S. Cunningham and X. Shao, *The Grid Audio-Visual Speech Corpus*, [doi:10.5281/zenodo.3625687](https://doi.org/10.5281/zenodo.3625687), CC BY 4.0. The dataset, my webcam recordings and the trained weights are not included in this repository.
