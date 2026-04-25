import tensorflow as tf
import os 
import numpy as np
import h5py
import pickle
from keras.utils import to_categorical
from keras.metrics import CategoricalAccuracy
import random
import collections

train_acc_metric = CategoricalAccuracy()
val_acc_metric = CategoricalAccuracy()


import shutil

def save_weights_process(tx_model, rx_model):
    os.makedirs("./trained_model", exist_ok=True)
    
    for filename in ["tx_model", "rx_model"]:
        path = os.path.join("./trained_model", filename)
        if os.path.exists(path):
            try:
                shutil.rmtree(path)
            except OSError:
                print(f"Warning: Could not remove {path}")

    # Use save_weights to bypass Keras custom layer serialization crash
    tx_model.save_weights("./trained_model/tx_model", save_format='tf')
    rx_model.save_weights("./trained_model/rx_model", save_format='tf')


class ClevrDataset(tf.keras.utils.Sequence):
    def __init__(self, data_dir, split='train', num_classes=28):
        with open(os.path.join(data_dir, f"{split}.pkl"), "rb") as f:
            self.data = pickle.load(f)

        self.data_dict = collections.defaultdict(list)
        for item in self.data:
            _, _, answer, _ = item
            self.data_dict[answer].append(item)

        self.shuffle()

        self.img = h5py.File(
            os.path.join(data_dir, f"image_{split}.h5"), "r"
        )

        with open(os.path.join(data_dir, "dic.pkl"), "rb") as f:
            dic = pickle.load(f)
        self.idx2word = {int(v): k for k, v in dic['word_dic'].items()}

        from transformers import BertTokenizer
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

        self.max_question_length = 46
        self.num_classes = num_classes

    def shuffle(self):
        self.data = []
        for _, items in self.data_dict.items():
            self.data += items
        random.shuffle(self.data)

    def pad_question(self, question):
        if len(question) >= self.max_question_length:
            return question[:self.max_question_length]
        else:
            return question + [0] * (self.max_question_length - len(question))

    def __getitem__(self, index):
        imgfile, question, answer, family = self.data[index]
        try:
            # CLEVR format: CLEVR_train_000000.png -> 0
            img_id = int(imgfile.rsplit("_", 1)[1][:-4])
        except IndexError:
            # FloodNet format: 10165.JPG -> 10165
            import re
            img_id = int(re.search(r'\d+', imgfile).group())

        # --- IMAGE FIX (THIS IS THE KEY PART) ---
        img = self.img[f"image_{img_id}"][()]          # (320,480,4)
        img = img[..., :3]                             # RGBA -> RGB
        img = tf.image.resize(img, (224, 224))         # resize
        img = tf.cast(img, tf.float32) / 255.0         # normalize
        # --------------------------------------

        # reconstruct string question
        words = [self.idx2word.get(int(idx), "") for idx in question if int(idx) in self.idx2word]
        sentence = " ".join(words)

        # tokenize with BERT
        encoding = self.tokenizer(
            sentence, 
            padding='max_length', 
            truncation=True, 
            max_length=self.max_question_length, 
            return_tensors='np'
        )
        input_ids = np.squeeze(encoding['input_ids'], axis=0)
        attention_mask = np.squeeze(encoding['attention_mask'], axis=0)

        return (
            img,
            tf.convert_to_tensor(input_ids, dtype=tf.int32),
            tf.convert_to_tensor(attention_mask, dtype=tf.int32),
            to_categorical(answer, num_classes=self.num_classes),
        )

    def __len__(self):
        return len(self.data)


def load_dataset(data_dir="data/", name="train", num_classes=28):
    return ClevrDataset(data_dir=data_dir, split=name, num_classes=num_classes)
