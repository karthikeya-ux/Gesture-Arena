"""
GestureArena - train the hand-gesture classifier (rock / paper / scissors).

Run in Google Colab (GPU runtime) or on your PC:
    python train_model.py

Steps (Modules 8, 9, 10 of the internship):
  1. download the Rock-Paper-Scissors dataset (TensorFlow, ~2,500 training + 372 test images)
  2. transfer learning with MobileNetV2 (frozen base), then fine-tuning
  3. evaluation: accuracy, confusion matrix, precision / recall / F1
  4. conversion to a quantised TensorFlow Lite model

Outputs: model/rps.tflite, model/labels.txt, training_curves.png,
         confusion_matrix.png, results.txt
"""
import os
import shutil
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

IMG_SIZE = (160, 160)
BATCH = 32
SEED = 42
tf.keras.utils.set_random_seed(SEED)

URLS = {
    "train": "https://storage.googleapis.com/download.tensorflow.org/data/rps.zip",
    "test": "https://storage.googleapis.com/download.tensorflow.org/data/rps-test-set.zip",
}


def fetch(name, url):
    """Download + unzip a dataset and return the folder that holds rock/paper/scissors."""
    dest = os.path.join("data", name)
    if not os.path.isdir(dest):
        archive = tf.keras.utils.get_file(f"{name}.zip", url, cache_dir=".",
                                          cache_subdir="downloads")
        with zipfile.ZipFile(archive) as z:
            z.extractall(dest)
    for root, dirs, _ in os.walk(dest):
        dirs[:] = [d for d in dirs if d != "__MACOSX"]
        if {"rock", "paper", "scissors"} <= set(dirs):
            return root
    raise SystemExit(f"Could not find rock/paper/scissors folders inside {dest}")


# ------------------------------------------------------------------ 1. data
train_root = fetch("train", URLS["train"])
test_root = fetch("test", URLS["test"])

train_ds, val_ds = tf.keras.utils.image_dataset_from_directory(
    train_root, validation_split=0.15, subset="both", seed=SEED,
    image_size=IMG_SIZE, batch_size=BATCH)
test_ds = tf.keras.utils.image_dataset_from_directory(
    test_root, image_size=IMG_SIZE, batch_size=BATCH, shuffle=False)

class_names = train_ds.class_names
print("Classes:", class_names)                      # ['paper', 'rock', 'scissors']
assert class_names == test_ds.class_names

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.shuffle(1000).prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)

# ------------------------------------------------------------------ 2. model
# Strong augmentation, because real webcam images differ from the dataset photos
augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.15),
    tf.keras.layers.RandomZoom(0.2),
    tf.keras.layers.RandomTranslation(0.1, 0.1),
    tf.keras.layers.RandomBrightness(0.2, value_range=(0, 255)),
    tf.keras.layers.RandomContrast(0.2),
], name="augmentation")

base = tf.keras.applications.MobileNetV2(
    input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet")
base.trainable = False

inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
x = augmentation(inputs)
x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1)(x)    # scale to [-1, 1]
x = base(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.3)(x)
outputs = tf.keras.layers.Dense(len(class_names), activation="softmax")(x)
model = tf.keras.Model(inputs, outputs)

stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                        restore_best_weights=True)

model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
print("\n--- Stage 1: training the new head ---")
h1 = model.fit(train_ds, validation_data=val_ds, epochs=8, callbacks=[stop])
_, acc_frozen = model.evaluate(test_ds, verbose=0)
print(f"Test accuracy after transfer learning: {acc_frozen:.4f}")

base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False
model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
print("\n--- Stage 2: fine-tuning ---")
h2 = model.fit(train_ds, validation_data=val_ds, epochs=8, callbacks=[stop])
_, acc_tuned = model.evaluate(test_ds, verbose=0)
print(f"Test accuracy after fine-tuning: {acc_tuned:.4f}")

# ------------------------------------------------------------ 3. evaluation
acc = h1.history["accuracy"] + h2.history["accuracy"]
val_acc = h1.history["val_accuracy"] + h2.history["val_accuracy"]
loss = h1.history["loss"] + h2.history["loss"]
val_loss = h1.history["val_loss"] + h2.history["val_loss"]
split = len(h1.history["accuracy"]) - 1

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(acc, label="Training"); plt.plot(val_acc, label="Validation")
plt.axvline(split, color="grey", ls="--", label="Fine-tuning starts")
plt.title("Accuracy"); plt.xlabel("Epoch"); plt.legend()
plt.subplot(1, 2, 2)
plt.plot(loss, label="Training"); plt.plot(val_loss, label="Validation")
plt.axvline(split, color="grey", ls="--")
plt.title("Loss"); plt.xlabel("Epoch"); plt.legend()
plt.tight_layout(); plt.savefig("training_curves.png", dpi=150); plt.close()

y_true, y_pred = [], []
for images, labels in test_ds:
    y_true.extend(labels.numpy())
    y_pred.extend(np.argmax(model.predict(images, verbose=0), axis=1))
y_true, y_pred = np.array(y_true), np.array(y_pred)
report = classification_report(y_true, y_pred, target_names=class_names, digits=3)
print("\n" + report)

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(5, 4.5))
plt.imshow(cm, cmap="Blues"); plt.colorbar()
plt.xticks(range(len(class_names)), class_names)
plt.yticks(range(len(class_names)), class_names)
for i in range(len(class_names)):
    for j in range(len(class_names)):
        plt.text(j, i, cm[i, j], ha="center", va="center",
                 color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Confusion matrix (test set)")
plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=150); plt.close()

# ------------------------------------------------- 4. convert to TensorFlow Lite
def to_tflite(m):
    try:
        conv = tf.lite.TFLiteConverter.from_keras_model(m)
        conv.optimizations = [tf.lite.Optimize.DEFAULT]      # dynamic-range quantisation
        return conv.convert()
    except Exception as err:                                  # fallback route
        print("Direct conversion failed, trying the SavedModel route:", err)
        shutil.rmtree("saved_model", ignore_errors=True)
        if hasattr(m, "export"):
            m.export("saved_model")
        else:
            m.save("saved_model")
        conv = tf.lite.TFLiteConverter.from_saved_model("saved_model")
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        return conv.convert()


tflite_model = to_tflite(model)
os.makedirs("model", exist_ok=True)
with open("model/rps.tflite", "wb") as f:
    f.write(tflite_model)
with open("model/labels.txt", "w") as f:
    f.write("\n".join(class_names))
model.save("rps_model.keras")

interp = tf.lite.Interpreter(model_content=tflite_model)
interp.allocate_tensors()
inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
correct = total = 0
for images, labels in test_ds:
    for img, lab in zip(images.numpy(), labels.numpy()):
        interp.set_tensor(inp["index"], np.expand_dims(img, 0).astype(np.float32))
        interp.invoke()
        correct += int(np.argmax(interp.get_tensor(out["index"])[0]) == lab)
        total += 1
acc_tflite = correct / total

summary = (
    f"Classes: {class_names}\n"
    f"Test accuracy - transfer learning : {acc_frozen*100:.2f}%\n"
    f"Test accuracy - after fine-tuning  : {acc_tuned*100:.2f}%\n"
    f"Test accuracy - TFLite (quantised) : {acc_tflite*100:.2f}%\n"
    f"Keras model size  : {os.path.getsize('rps_model.keras')/1e6:.2f} MB\n"
    f"TFLite model size : {os.path.getsize('model/rps.tflite')/1e6:.2f} MB\n\n{report}"
)
print("\n" + summary)
with open("results.txt", "w") as f:
    f.write(summary)
print("Done. Now run: python app.py")
