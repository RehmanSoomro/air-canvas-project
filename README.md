# air-canvas-project

# Air Canvas

**A real-time hand-gesture drawing and digit-recognition system.**
Draw digits in the air with your finger in front of a camera, and a neural network recognises them.

Artificial Intelligence, Fall 2026, Institute of Business Management (CCSIS)

**Team:** Abdul Rehman Soomro (20241-36761) and Raza Hassan (20241-36861)

---

## Quick start (for the instructor)

There are three ways to see the project. The first is the fastest.

1. **Run the Windows app.** Download `AirCanvas.zip` from the [Releases page](../../releases/latest), unzip it, and double-click `AirCanvas.exe` (the zip is the whole folder, so keep its files together). Windows may show "Windows protected your PC" because the app is not code-signed: click **More info**, then **Run anyway**.
2. **Run from source.** See [Run from source](#run-from-source-windows) below. It takes five commands.
3. **Read the report.** The full project report is in the [`docs`](docs) folder.

A camera is needed to run the app. If the PC has no webcam, a phone can be used as a camera (see [Camera setup](#camera-setup)).

---

## What it does

- Tracks your hand in real time and uses the **index fingertip as a pen**.
- Switches between **draw, hover, colour selection and clear** using hand gestures only.
- Draws smooth strokes on a virtual canvas laid over the live video.
- Recognises the drawn digit (0 to 9) with a **CNN trained on MNIST** and shows the prediction with its confidence.
- Lets the user log the true digit after each prediction, so accuracy on air-drawn digits can be measured.

## Gestures and controls

| Hand pose | Mode | What happens |
|---|---|---|
| Only the index finger raised | **Draw** | A line follows your fingertip |
| Index and middle fingers raised | **Hover** | The pen is lifted. Pointing at a colour circle selects it |
| Fist held for 1 second | **Clear** | The canvas is wiped |

Click the **Air Canvas** window first, then use the keyboard:

| Key | Action |
|---|---|
| `R` | Recognise the drawn digit |
| `0` to `9` | After a prediction, log the true digit to `results.csv` and clear the canvas |
| `C` | Clear the canvas |
| `S` | Save the drawing as an image |
| `[` and `]` | Smaller or larger brush |
| `K` | Show or hide the hand skeleton |
| `H` | Show or hide the help overlay |
| `Q` | Quit |

Tip: draw the digit large, upright and in one stroke, using about a third of the screen.

---

## How it works

```
Camera frame -> mirror + BGR to RGB -> MediaPipe Hands (21 landmarks)
     -> gesture logic (draw / hover / clear) -> canvas layer (smoothed strokes)
     -> preprocessing (crop, centre, thicken, 28x28) -> CNN (ONNX) -> digit + confidence
```

1. **Hand tracking.** MediaPipe Hands (pretrained by Google) finds 21 landmarks on the hand in every frame. Landmark 8 is the index fingertip.
2. **Gestures.** A finger counts as raised when its tip is higher on screen than its middle joint. The pattern of raised fingers picks the mode.
3. **Smoothing.** The fingertip position is smoothed with an exponential moving average (factor 0.5) so lines are not jittery.
4. **Canvas.** Strokes are drawn on a separate black image and copied onto the video wherever they are not black.
5. **Preprocessing.** The drawing is cropped, centred in a square, thickened, resized to 20 x 20 and placed in a 28 x 28 black image, which matches the MNIST format.
6. **Recognition.** A small CNN returns ten scores, softmax turns them into probabilities, and the largest gives the digit and the confidence.

### The model

The CNN was trained in PyTorch on Google Colab and exported to ONNX (`digit_cnn.onnx`), so the app only needs OpenCV to run it.

| Layer | Output shape | Parameters |
|---|---|---|
| Input | 1 x 28 x 28 | 0 |
| Conv2D (32 filters, 3 x 3) + ReLU | 32 x 26 x 26 | 320 |
| Max pooling (2 x 2) | 32 x 13 x 13 | 0 |
| Conv2D (64 filters, 3 x 3) + ReLU | 64 x 11 x 11 | 18,496 |
| Max pooling (2 x 2) | 64 x 5 x 5 | 0 |
| Flatten + dropout (0.3) | 1,600 | 0 |
| Dense (10) + softmax | 10 | 16,010 |

Training: MNIST (54,000 train, 6,000 validation, 10,000 test), Adam optimiser (learning rate 0.001), cross-entropy loss, batch size 128, 8 epochs, with data augmentation (rotation up to 10 degrees, shifts up to 10%, scaling 0.9 to 1.1).

### Results

| Metric | Result |
|---|---|
| MNIST test accuracy | **98.99%** (10,000 unseen images) |
| Macro-average precision, recall, F1-score | 0.99, 0.99, 0.99 |

Accuracy on digits drawn in the air is measured separately with the logging feature (`R`, then the true digit). The samples are saved in `results.csv`, and `evaluation/evaluate.py` summarises them. Air-drawn digits are shakier than paper handwriting, so their accuracy is expected to be lower than the MNIST figure.

---

## Run from source (Windows)

You need **Python 3.12** from [python.org](https://www.python.org/downloads/windows/). Tick **Add python.exe to PATH** during installation. Newer Python versions are not supported by MediaPipe yet.

Open a terminal in the project folder and run:

```
py -3.12 -m venv venv312
venv312\Scripts\activate
python -m pip install -r requirements.txt
python air_canvas.py
```

If PowerShell says that running scripts is disabled, run this once and try the activate line again:

```
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

To use a different camera, pass its number: `python air_canvas.py 1`.

### Pinning versions

`requirements.txt` lists the main libraries. To record the exact versions that work on your own computer, run this in the activated environment and replace the file with the result:

```
python -m pip freeze | findstr /i "mediapipe numpy opencv protobuf" | Out-File -Encoding ascii requirements.txt
```

## Camera setup

The app uses camera 0 by default.

- **Laptop webcam:** nothing to do.
- **No webcam:** install the free **Iriun Webcam** app on a phone and on the PC (same Wi-Fi, or a USB cable). The phone then appears as an ordinary camera.
- **Wrong camera opens:** run `python air_canvas.py 1` (or `2`), or start `AirCanvas.exe 1` from a terminal.

## Build the .exe yourself

With the virtual environment active, run `build_exe.bat`. It uses PyInstaller and creates `dist\AirCanvas\AirCanvas.exe`. Zip the whole `dist\AirCanvas` folder to share it. The exe is not committed to the repository because of its size. It is published on the Releases page.

If `AirCanvas.exe` closes immediately, start it from a terminal (`.\AirCanvas.exe`) to see the error message.

---

## Project structure

```
air-canvas/
├── air_canvas.py                 Main application (hand tracking, drawing, recognition, interface)
├── air_canvas_multidigit.py      Optional version that recognises up to 3 digits drawn with gaps between them
├── digit_cnn.onnx                Trained digit recognition model
├── requirements.txt              Python libraries
├── build_exe.bat                 Builds the Windows exe with PyInstaller
├── training/                     Colab notebook used to train and export the CNN
├── evaluation/                   evaluate.py, results.csv and result figures
├── docs/                         Project report and screenshots
└── README.md
```

## Retraining the model

Open the notebook in `training/` in [Google Colab](https://colab.research.google.com), run all cells, and download the generated `digit_cnn.onnx`. Replace the file in the project folder. The input must stay 1 x 1 x 28 x 28, with ten outputs.

## Troubleshooting

| Problem | Fix |
|---|---|
| `module 'mediapipe' has no attribute 'solutions'` | Use Python 3.12 and `mediapipe==0.10.21` |
| "Camera not working" or a black window | Close apps that use the camera, or try camera 1 or 2 |
| `pip.exe` or a DLL is blocked ("Application Control policy") | Use `python -m pip install ...`. On managed PCs some compiled libraries may be blocked, so try another computer |
| Hand not detected | Improve the lighting and keep the hand 30 to 60 cm from the camera |
| Keys do nothing | Click the Air Canvas window so that it has focus |
| Lines look jagged | Move slower, or lower `ALPHA` at the top of `air_canvas.py` |

Settings such as `ALPHA` (smoothing), `HOLD_SECONDS` (fist hold time) and `PALETTE` (colours) are at the top of `air_canvas.py`.

## Limitations and future work

- Hand detection depends on lighting and background, and phone camera streams can add delay.
- Only single digits from 0 to 9 are supported in `air_canvas.py`, drawn in one stroke. The multi-digit version needs a clear gap between digits.
- The model was trained on MNIST only. Possible improvements: fine-tuning on air-drawn samples, recognising letters and shapes (EMNIST, Quick, Draw!), and testing with more users.

## Acknowledgements

[MediaPipe Hands](https://developers.google.com/mediapipe) by Google, the [MNIST database](http://yann.lecun.com/exdb/mnist/) by LeCun, Cortes and Burges, [OpenCV](https://opencv.org/), [PyTorch](https://pytorch.org/), [NumPy](https://numpy.org/) and [ONNX](https://onnx.ai/).

*Academic project for Artificial Intelligence*
