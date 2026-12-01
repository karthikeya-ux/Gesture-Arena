# GestureArena - Rock-Paper-Scissors with your webcam (MobileNetV2 + TensorFlow Lite + Flask)

AIML Virtual Internship project (Modules 6-10: live camera feed, custom image classifier,
TensorFlow Lite, backend integration, evaluation).

## Requirements
- Python 3.9 - 3.12 (TensorFlow does not support newer versions yet)
- Internet on the first run (downloads the dataset ~200 MB and MobileNetV2 weights ~10 MB)
- A webcam for live play (you can also upload photos instead)

## Step 1 - Install  (open a terminal inside the GestureArena folder)

Windows:
    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt

Mac / Linux:
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

## Step 2 - Train the model (about 5-15 minutes; faster in Google Colab with a GPU)
    python train_model.py

Creates:
    model/rps.tflite, model/labels.txt     -> used by the web app
    results.txt                            -> accuracy numbers and precision/recall/F1 for the report
    training_curves.png, confusion_matrix.png

Google Colab option: upload train_model.py, choose Runtime > Change runtime type > GPU, then run
    !python train_model.py
and download the `model/` folder, `results.txt` and the two PNG files.
Put the `model/` folder inside this project folder.

## Step 3 - Run the game
    python app.py

Open http://127.0.0.1:5000 in Chrome or Edge. Click "Start camera" (allow camera access),
then "Play round". Stop the server with Ctrl+C.

## Screenshots to take for the report
1. Home page with the camera running and live prediction bars
2. A round result showing "You win!" (or lose/draw) and the scoreboard
3. A round with a different gesture (rock / paper / scissors - show all three if possible)
4. The About page (http://127.0.0.1:5000/about)
5. Terminal after `python train_model.py` (shows accuracy and the classification report)
6. confusion_matrix.png and training_curves.png

## Tips
- The training photos are synthetic hands on a plain background. For best live results use good
  light, a plain background, and hold ONE hand in the middle, close to the camera.
- If a gesture is below 60% confidence the round is not counted ("Gesture not clear").
- Camera access only works on http://127.0.0.1 / localhost (or https).

## API (optional screenshot)
    curl -X POST -F "image=@hand.jpg" http://127.0.0.1:5000/api/predict
    curl -X POST -F "image=@hand.jpg" http://127.0.0.1:5000/api/play

## Files
    train_model.py   data download, transfer learning, fine-tuning, evaluation, TFLite conversion
    app.py           Flask server + game logic
    templates/ static/   web pages and styling

## Troubleshooting
- "Model not found": run `python train_model.py` first and make sure model/rps.tflite exists.
- Camera does not start: allow camera permission in the browser and close other apps using the camera.
- Dataset download fails: check your internet connection and run the command again.
