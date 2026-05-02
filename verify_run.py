#!/usr/bin/env python3
"""
End-to-end smoke test for the lip-reading notebook logic (no Jupyter).
Run from project root:  .venv/bin/python verify_run.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
# Apple Metal + dynamic padded shapes from tf.data can hit MPSGraph assertions; use CPU for this smoke test.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
import tensorflow as tf

# Hide GPU devices before any op runs (Metal plugin can mis-handle variable spatial dims in Conv3D batches).
try:
    tf.config.set_visible_devices([], "GPU")
except Exception:
    pass

from matplotlib import pyplot as plt

plt.switch_backend("Agg")

import cv2
import imageio

# --- Vocab (same as notebook) ---
vocab = [x for x in "abcdefghijklmnopqrstuvwxyz'?123456789 "]
char_to_num = tf.keras.layers.StringLookup(vocabulary=vocab, oov_token="")
num_to_char = tf.keras.layers.StringLookup(
    vocabulary=char_to_num.get_vocabulary(), oov_token="", invert=True
)


def load_video(path):
    frames = []
    cap = cv2.VideoCapture(path)
    while cap.isOpened():
        ret, frame = cap.read()
        if ret:
            frame = tf.image.rgb_to_grayscale(frame)
            frame = tf.image.resize(frame, (128, 128))
            frame = tf.reshape(frame, (frame.shape[0], frame.shape[1], 1))
            frames.append(frame)
        else:
            break
    cap.release()
    return tf.stack(frames, axis=0)


def load_alignments(path: str) -> tf.Tensor:
    with open(path, "r") as f:
        lines = f.readlines()
    all_tokens_as_chars = []
    for line in lines:
        line = line.split()
        if line[2] != "sil":
            if len(all_tokens_as_chars) > 0:
                all_tokens_as_chars.append(" ")
            for char in line[2]:
                all_tokens_as_chars.append(char)
    return char_to_num(tf.constant(all_tokens_as_chars))


def load_data(path):
    path_str = bytes.decode(path.numpy())
    normalized_path_str = path_str.replace("\\", "/")
    base_name_with_ext = os.path.basename(normalized_path_str)
    file_name = os.path.splitext(base_name_with_ext)[0]
    video_path = os.path.join("data", "s1", f"{file_name}.mpg")
    alignment_path = os.path.join("data", "alignments", "s1", f"{file_name}.align")
    if not os.path.exists(video_path):
        raise FileNotFoundError(video_path)
    if not os.path.exists(alignment_path):
        raise FileNotFoundError(alignment_path)
    frames = load_video(video_path)
    alignments = load_alignments(alignment_path)
    return frames, alignments


def mappable_function(path: str):
    result = tf.py_function(load_data, [path], (tf.float32, tf.int64))
    return result


def CTCLoss(y_true, y_pred):
    batch_len = tf.cast(tf.shape(y_true)[0], dtype="int64")
    input_length = tf.cast(tf.shape(y_pred)[1], dtype="int64")
    label_length = tf.cast(tf.shape(y_true)[1], dtype="int64")
    input_length = input_length * tf.ones(shape=(batch_len, 1), dtype="int64")
    label_length = label_length * tf.ones(shape=(batch_len, 1), dtype="int64")
    return tf.keras.backend.ctc_batch_cost(y_true, y_pred, input_length, label_length)


def main() -> int:
    root = os.path.dirname(os.path.abspath(__file__))
    os.chdir(root)

    if not os.path.isdir(os.path.join("data", "s1")):
        print("ERROR: data/s1 not found. Unzip data.zip in the project folder.", file=sys.stderr)
        return 1

    print("1) load_data smoke test…")
    test_path = "./data/s1/bbal6n.mpg"
    frames, alignments = load_data(tf.convert_to_tensor(test_path))
    _ = np.squeeze(frames[40].numpy())
    print("   frames:", frames.shape, "alignments:", alignments.shape)

    print("2) tf.data pipeline (2 batches)…")
    data = tf.data.Dataset.list_files("./data/s1/*.mpg")
    data = data.shuffle(500, reshuffle_each_iteration=False)
    data = data.map(mappable_function)
    data = data.padded_batch(2, padded_shapes=([75, None, None, None], [40]))
    data = data.prefetch(tf.data.AUTOTUNE)
    train = data.take(450)
    test = data.skip(450)
    it = train.as_numpy_iterator()
    batch_x, batch_y = next(it)
    print("   batch shapes:", batch_x.shape, batch_y.shape)

    print("3) build model…")
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import (
        Activation,
        Bidirectional,
        Conv3D,
        Dense,
        Dropout,
        Flatten,
        LSTM,
        MaxPool3D,
        TimeDistributed,
    )
    from tensorflow.keras.optimizers import Adam

    model = Sequential()
    model.add(Conv3D(128, 3, input_shape=(75, 128, 128, 1), padding="same"))
    model.add(Activation("relu"))
    model.add(MaxPool3D((1, 2, 2)))
    model.add(Conv3D(256, 3, padding="same"))
    model.add(Activation("relu"))
    model.add(MaxPool3D((1, 2, 2)))
    model.add(Conv3D(75, 3, padding="same"))
    model.add(Activation("relu"))
    model.add(MaxPool3D((1, 2, 2)))
    model.add(TimeDistributed(Flatten()))
    model.add(Bidirectional(LSTM(128, kernel_initializer="Orthogonal", return_sequences=True)))
    model.add(Dropout(0.5))
    model.add(Bidirectional(LSTM(128, kernel_initializer="Orthogonal", return_sequences=True)))
    model.add(Dropout(0.5))
    model.add(Dense(char_to_num.vocabulary_size() + 1, kernel_initializer="he_normal", activation="softmax"))

    print("4) predict (batch 2)…")
    yhat = model.predict(batch_x, verbose=0)
    print("   yhat:", yhat.shape)

    print("5) compile + train 1 step…")
    model.compile(optimizer=Adam(learning_rate=0.0001), loss=CTCLoss)
    loss = model.train_on_batch(batch_x, batch_y)
    print("   loss:", loss)

    print("6) CTC decode sample…")
    decoded = tf.keras.backend.ctc_decode(yhat, input_length=[75, 75], greedy=True)[0][0].numpy()
    print("   decoded batch shape:", decoded.shape)

    os.makedirs("models", exist_ok=True)
    print("OK — pipeline matches the notebook; safe to run cells in Jupyter with kernel 'Python (LipRead)'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
