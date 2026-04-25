
import argparse
import os
import numpy as np
import tensorflow as tf
from keras.models import load_model
from models import Chan_Model, build_transmitter_model, build_receiver_model, perfect_channel_estimation
from utils import *
import pickle
import pandas as pd
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description='Multi-modal VQA with Semantic Communication Inference')
parser.add_argument('--data_dir', type=str, default='data/')
parser.add_argument('--train_model_dir', type=str, default='./trained_model/')
parser.add_argument('--snr', type=int, default=10)
parser.add_argument('--channel_type', type=str, default='awgn', help="awgn or rician or rayleigh")
parser.add_argument('--output_file', type=str, default='predictions.csv')
args = parser.parse_args()

if __name__ == "__main__":
    channel_type = args.channel_type
    train_model_dir = args.train_model_dir
    data_dir = args.data_dir
    snr = args.snr
    output_file = args.output_file

    print(f"Running inference on {data_dir} with SNR={snr}, Channel={channel_type}")

    # Load dictionary to get num_classes and reverse mapping
    with open(os.path.join(data_dir, 'dic.pkl'), 'rb') as f:
        dic = pickle.load(f)
    
    answer_dic = dic['answer_dic']
    word_dic = dic['word_dic']
    num_classes = len(answer_dic)
    print(f"Detected {num_classes} classes")

    # Create reverse dictionary: index -> answer
    idx_to_ans = {v: k for k, v in answer_dic.items()}

    # Create reverse dictionary: index -> word (for question reconstruction)
    idx_to_word = {v: k for k, v in word_dic.items()}

    # Load numpy weights instead of relying on Keras serializers
    print("Loading models via deep numpy arrays...")
    tx_model = build_transmitter_model()
    tx_weights = np.load(os.path.join(train_model_dir, "tx_weights.npy"), allow_pickle=True)
    tx_model.set_weights(tx_weights)
    
    rx_model = build_receiver_model(num_classes=num_classes)
    rx_weights = np.load(os.path.join(train_model_dir, "rx_weights.npy"), allow_pickle=True)
    rx_model.set_weights(rx_weights)
    
    chan_layer = Chan_Model('Channel')

    # Load Test Dataset
    # Make sure split='test' works in load_dataset
    print("Loading test dataset...")
    test_dataset = load_dataset(data_dir, 'test', num_classes=num_classes)

    # Use batch size 1 to process individually and keep track of IDs
    # But for speed let's use batch size 32 and reconstruct
    batch_size = 32
    dataloader = tf.data.Dataset.from_generator(lambda: test_dataset,
                    output_signature=(
                    tf.TensorSpec(shape=(224, 224, 3), dtype=tf.float32),
                    tf.TensorSpec(shape=(46,), dtype=tf.int32),
                    tf.TensorSpec(shape=(46,), dtype=tf.int32),
                    tf.TensorSpec(shape=(num_classes,), dtype=tf.float32),)) # Dummy answers
    
    # Do NOT shuffle for inference to maintain order if possible?
    # Generator order matches data list order in test_dataset.data
    dataloader = dataloader.batch(batch_size)

    predictions = []
    
    # We iterate over dataloader and manual index to match with original data
    data_idx = 0
    total_samples = len(test_dataset)

    print(f"Processing {total_samples} samples...")
    progbar = tf.keras.utils.Progbar(total_samples)

    for step, (X_batch, Q_batch, Mask_batch, _) in enumerate(dataloader):
        # Predict
        img_chan_output, txt_chan_output = tx_model.predict([X_batch, Q_batch, Mask_batch], verbose=0)
        
        # Channel
        img_tx_chan = chan_layer(img_chan_output, snr, channel_type=channel_type)
        txt_tx_chan = chan_layer(txt_chan_output, snr, channel_type=channel_type)
        
        # FIXED: Feed the noisy semantic channel outputs into the receiver!
        cls_output = rx_model.predict([img_tx_chan, txt_tx_chan], verbose=0)
        
        # Get predicted class indices
        pred_indices = np.argmax(cls_output, axis=1)
        
        # Map to answers
        current_batch_size = X_batch.shape[0]
        
        for i in range(current_batch_size):
            # Get original metadata
            item = test_dataset.data[data_idx] # (imgfile, question_token, ans_idx, family)
            img_file = item[0]
            # Reconstruct question
            q_tokens = item[1]
            q_text = " ".join([idx_to_word.get(idx, "") for idx in q_tokens if idx != 0])
            
            pred_ans = idx_to_ans.get(pred_indices[i], "<unk>")
            
            predictions.append({
                'Image_ID': img_file,
                'Question': q_text,
                'Predicted_Answer': pred_ans
            })
            
            data_idx += 1
            
        progbar.add(current_batch_size)

    # Save to CSV
    df = pd.DataFrame(predictions)
    df.to_csv(output_file, index=False)
    print(f"\nSaved predictions to {output_file}")

    # Visualize first 5
    vis_dir = "results/inference_vis"
    os.makedirs(vis_dir, exist_ok=True)
    
    print(f"Visualizing samples to {vis_dir}...")
    for i in range(min(10, len(predictions))):
        row = df.iloc[i]
        img_name = row['Image_ID']
        
        # Find image path
        # Assuming FloodNet structure
        base_path = os.path.join(args.data_dir, '..', 'FloodNet', 'FloodNet', 'Images', 'Test_Image') # Fallback
        # But data_dir points to processed data. Raw data is elsewhere.
        # We can try to load from h5? No, easier to just load from raw if we know path.
        # But raw path might be tricky.
        # Let's try to find it.
        
        # Or just use the processed tensor if we saved it? We discarded it.
        # Let's try to locate the file.
        # Step 1: Check known location
        img_path = None
        possible_roots = ['../FloodNet/FloodNet/Images/Test_Image', '../FloodNet/Images/Test_Image']
        for root in possible_roots:
            p = os.path.join(root, img_name)
            if os.path.exists(p):
                img_path = p
                break
        
        if img_path:
            plt.figure(figsize=(8, 8))
            img = plt.imread(img_path)
            plt.imshow(img)
            plt.title(f"Q: {row['Question']}\nA: {row['Predicted_Answer']}")
            plt.axis('off')
            plt.savefig(os.path.join(vis_dir, f"inf_{i}.png"))
            plt.close()
        else:
             print(f"Could not find image {img_name} for visualization")

