import argparse
import math
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import Model

# -------------------- GPU SETUP --------------------
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"GPUs detected: {len(gpus)}")
    except RuntimeError as e:
        print(e)
else:
    print("No GPU detected, using CPU.")

from models import build_transmitter_model, build_receiver_model
from utils import load_dataset, save_weights_process


parser = argparse.ArgumentParser(
    description="Multi-modal VQA with Semantic Communication"
)
parser.add_argument("--data_dir", type=str, default="data/")
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--num_epochs", type=int, default=10)
parser.add_argument("--steps_per_epoch", type=int, default=None)
parser.add_argument("--validation_steps", type=int, default=None)
parser.add_argument("--learning_rate", type=float, default=2e-5)
parser.add_argument("--snr", type=int, default=10, help="Signal-to-noise ratio in dB")
parser.add_argument("--channel_type", type=str, default="awgn", help="awgn, rician, or rayleigh")
args = parser.parse_args()


import pickle
import os

if __name__ == "__main__":

    opt = Adam(learning_rate=args.learning_rate)

    # Load dictionary to get num_classes
    with open(os.path.join(args.data_dir, 'dic.pkl'), 'rb') as f:
        dic = pickle.load(f)
    num_classes = len(dic['answer_dic'])
    print(f"Detected {num_classes} classes from {args.data_dir}")

    # Models
    tx_model = build_transmitter_model()
    rx_model = build_receiver_model(num_classes=num_classes)

    # Direct TX → RX connection (no channel noise — noiseless baseline)
    cls_output = rx_model(tx_model.output)
    sc_model = Model(tx_model.input, cls_output, name="sc_model")

    sc_model.compile(
        optimizer=opt,
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    # Load datasets
    train_dataset = load_dataset(args.data_dir, "train", num_classes=num_classes)
    val_dataset = load_dataset(args.data_dir, "val", num_classes=num_classes)

    # tf.data pipelines
    train_dataloader = tf.data.Dataset.from_generator(
        lambda: train_dataset,
        output_signature=(
            tf.TensorSpec((224, 224, 3), tf.float32),
            tf.TensorSpec((46,), tf.int32),
            tf.TensorSpec((46,), tf.int32),
            tf.TensorSpec((num_classes,), tf.float32),
        ),
    ).shuffle(1024).repeat().batch(args.batch_size).prefetch(tf.data.AUTOTUNE)

    val_dataloader = tf.data.Dataset.from_generator(
        lambda: val_dataset,
        output_signature=(
            tf.TensorSpec((224, 224, 3), tf.float32),
            tf.TensorSpec((46,), tf.int32),
            tf.TensorSpec((46,), tf.int32),
            tf.TensorSpec((num_classes,), tf.float32),
        ),
    ).repeat().batch(args.batch_size).prefetch(tf.data.AUTOTUNE)

    # Custom Callback to bypass Keras subclass serialization bugs
    class KeepBestWeights(tf.keras.callbacks.Callback):
        def __init__(self):
            super().__init__()
            self.best_val_loss = float('inf')
            self.best_weights = None

        def on_epoch_end(self, epoch, logs=None):
            current_val_loss = logs.get('val_loss')
            if current_val_loss is not None and current_val_loss < self.best_val_loss:
                self.best_val_loss = current_val_loss
                print(f"\nval_loss improved to {current_val_loss:.5f}, buffering epoch weights in memory!")
                self.best_weights = self.model.get_weights()

    os.makedirs("./trained_model", exist_ok=True)
    best_weights_callback = KeepBestWeights()

    sc_model.fit(
        train_dataloader.map(lambda img, q, mask, a: ((img, q, mask), a)),
        validation_data=val_dataloader.map(lambda img, q, mask, a: ((img, q, mask), a)),
        epochs=args.num_epochs,
        steps_per_epoch=args.steps_per_epoch if args.steps_per_epoch else math.ceil(len(train_dataset) / args.batch_size),
        validation_steps=args.validation_steps if args.validation_steps else math.ceil(len(val_dataset) / args.batch_size),
        callbacks=[best_weights_callback]
    )

    # Split and save weights
    print(f"\nRestoring the best validation weights (val_loss: {best_weights_callback.best_val_loss:.5f}) for final save...")
    if best_weights_callback.best_weights is not None:
        sc_model.set_weights(best_weights_callback.best_weights)
        print("Best weights successfully restored!")
    else:
        print("Warning: Could not restore best weights. Saving last epoch instead.")
    sc_weights = sc_model.get_weights()
    tx_len = len(tx_model.get_weights())

    import numpy as np
    tx_weights = sc_weights[:tx_len]
    rx_weights = sc_weights[tx_len:]

    print("\nSaving raw numpy weights permanently to bypass Keras graph serialization crashes...")
    np.save("./trained_model/tx_weights.npy", np.array(tx_weights, dtype=object), allow_pickle=True)
    np.save("./trained_model/rx_weights.npy", np.array(rx_weights, dtype=object), allow_pickle=True)
    print("Numpy arrays saved! Training script natively completed without Keras backend calls.")
