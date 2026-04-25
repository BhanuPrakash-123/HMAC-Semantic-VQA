import tensorflow as tf
import os
import numpy as np
import cv2
import h5py
from glob import glob
import json
from PIL import Image
from tqdm import tqdm
import pickle
import nltk
import argparse
import nltk
import ssl

try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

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


# -------------------- ARGPARSE --------------------
parser = argparse.ArgumentParser(description='Multi-modal VQA with Semantic Communication')
parser.add_argument('--raw_data_dir', type=str, default='./CLEVR_v1.0/', required=True)
parser.add_argument('--dataset_type', type=str, default='clevr', choices=['clevr', 'floodnet'], help='Dataset type: clevr or floodnet')
args = parser.parse_args()


# -------------------- HELPER: GET PATHS --------------------
def get_paths(args, split):
    if args.dataset_type == 'clevr':
        image_dir = os.path.join(args.raw_data_dir, 'images', split)
        question_file = os.path.join(args.raw_data_dir, 'questions', f'CLEVR_{split}_questions.json')
        output_dir = './data'
    elif args.dataset_type == 'floodnet':
        # Map splits to FloodNet folder names
        split_map = {
            'train': ('Train_Image', 'Training Question.json'),
            'val': ('Valid_Image', 'Valid Question.json'),
            'test': ('Test_Image', 'Test Question.json')
        }
        img_folder, q_file = split_map[split]
        
        # Check for nested FloodNet/FloodNet structure
        base_path = os.path.join(args.raw_data_dir, 'FloodNet', 'FloodNet') if os.path.exists(os.path.join(args.raw_data_dir, 'FloodNet', 'FloodNet')) else os.path.join(args.raw_data_dir, 'FloodNet')
        # If user passes direct path like ./FloodNet
        if not os.path.exists(base_path) and os.path.exists(os.path.join(args.raw_data_dir, 'Images')):
             base_path = args.raw_data_dir

        image_dir = os.path.join(base_path, 'Images', img_folder)
        question_file = os.path.join(base_path, 'Questions', q_file)
        output_dir = './data/floodnet'
    
    return image_dir, question_file, output_dir


# -------------------- IMAGE RESIZE --------------------
def resize_img(args):
    """
    Resize images to 224x224
    """
    # ... (Logic remains similar, but using get_paths would be better if resizing is needed)
    # For now, skipping resize_img modification as it's optional and not the main target
    pass 


# -------------------- FLOODNET SPLIT HELPER --------------------
def get_floodnet_split(args):
    """
    Reads Training Question.json and splits it 80/20.
    Returns (train_questions, val_questions).
    """
    image_dir, question_file, _ = get_paths(args, 'train')
    with open(question_file, 'r') as f:
        data = json.load(f)
    
    if 'questions' in data:
        questions_list = data['questions']
    elif isinstance(data, dict):
        questions_list = list(data.values())
    else:
        questions_list = data
        
    # Shuffle consistently
    import random
    random.seed(42)
    random.shuffle(questions_list)
    
    split_idx = int(0.8 * len(questions_list))
    train_q = questions_list[:split_idx]
    val_q = questions_list[split_idx:]
    
    return train_q, val_q


# -------------------- IMAGE PREPROCESSING --------------------
def preprocessing_image(args):
    """
    Creates image_train.h5 and image_val.h5
    """
    sample_split = 'train' # just to get output_dir
    _, _, output_dir = get_paths(args, sample_split)
    os.makedirs(output_dir, exist_ok=True)
    
    # --- FLOODNET SPECIAL HANDLING ---
    # --- FLOODNET SPECIAL HANDLING ---
    if args.dataset_type == 'floodnet':
        train_q, val_q = get_floodnet_split(args)
        
        # Load TEST split
        _, test_q_file, _ = get_paths(args, 'test')
        if os.path.exists(test_q_file):
             with open(test_q_file, 'r') as f:
                test_q_data = json.load(f)
             if isinstance(test_q_data, dict):
                 test_q = list(test_q_data.values())
             else:
                 test_q = test_q_data
        else:
            test_q = []
        
        splits = [('train', train_q), ('val', val_q), ('test', test_q)]
        
        for split_name, q_list in splits:
            if not q_list:
                print(f"Skipping {split_name} (empty)")
                continue

            # Get image dir for this split
            # Note: get_paths for 'train' returns Train_Image, 'val' -> Valid_Image (original), 'test' -> Test_Image
            # Our train/val split uses Train_Image, but 'test' uses Test_Image.
            if split_name in ['train', 'val']:
                image_dir, _, _ = get_paths(args, 'train')
            else:
                 image_dir, _, _ = get_paths(args, split_name)

            output_file = os.path.join(output_dir, f'image_{split_name}.h5')
            print(f"Processing {split_name} split -> {output_file} ({len(q_list)} samples)")
            
            # Extract Image IDs/Filenames from q_list
            try:
                first_q = q_list[0]
                if 'Image_ID' in first_q:
                     image_filenames = [q['Image_ID'] for q in q_list]
                     image_filenames = [str(f) for f in image_filenames]
                     image_filenames = [f if f.lower().endswith(('.jpg', '.png')) else f"{f}.jpg" for f in image_filenames]
                     image_ids = [int(os.path.splitext(f)[0]) for f in image_filenames]
                else:
                    # Fallback
                    img_key = 'image_filename' if 'image_filename' in first_q else 'image_id'
                    image_filenames = [q[img_key] for q in q_list]
                    image_ids = [int(os.path.splitext(f)[0]) for f in image_filenames]
            except Exception as e:
                print(f"Error parsing image IDs for {split_name}: {e}")
                continue

            with h5py.File(output_file, 'w') as hf:
                added = set()
                for i in tqdm(range(len(image_filenames)), desc=f"Processing {split_name} images"):
                    img_id = image_ids[i]
                    if img_id in added:
                        continue
                    
                    fname = image_filenames[i]
                    img_path = os.path.join(image_dir, fname)
                    
                    try:
                        img_raw = tf.io.read_file(img_path)
                        img_tensor = tf.io.decode_image(img_raw, channels=3, expand_animations=False)
                        img_resized = tf.image.resize(img_tensor, [224, 224])
                        img = tf.cast(img_resized, tf.uint8).numpy()
                        
                        hf.create_dataset(f'image_{img_id}', data=img, compression='gzip', compression_opts=5)
                        added.add(img_id)
                    except Exception as e:
                        # print(f"Could not process {fname}: {e}")
                        pass
        return
    # ---------------------------------

    for split in ['train', 'val']:
        image_dir, question_file, _ = get_paths(args, split)
        
        # Check if files exist
        if not os.path.exists(image_dir) or not os.path.exists(question_file):
            print(f"Skipping {split}: Missing {image_dir} or {question_file}")
            continue

        output_file = os.path.join(output_dir, f'image_{split}.h5')
        print(f"Processing {split} -> {output_file}")

        with open(question_file, 'r') as f:
            data = json.load(f)

        # FloodNet keys might differ slightly? Assuming standard VQA format for now based on user desc.
        # If FloodNet JSON structure is different, we might need adjustments. 
        # But usually 'questions' key exists.
        
        # Check for FloodNet specific structure if needed
        if 'questions' in data:
            questions_list = data['questions']
        elif isinstance(data, dict):
            questions_list = list(data.values())
        else:
            questions_list = data

        # For CLEVR: q['image_filename']
        # For FloodNet: Need to verify if it uses 'image_filename' or similar. 
        # Assuming consistency for now, but adding a check.
        
        try:
             # Try to peek at first item
            first_q = questions_list[0] if isinstance(questions_list, list) else list(questions_list)[0]
            
            # FloodNet uses 'Image_ID', CLEVR uses 'image_filename' or 'image_index'
            if 'Image_ID' in first_q:
                image_filenames = [q['Image_ID'] for q in questions_list]
                # Ensure they are strings
                image_filenames = [str(f) for f in image_filenames]
                # If they don't have extension, add .jpg
                image_filenames = [f if f.lower().endswith(('.jpg', '.png')) else f"{f}.jpg" for f in image_filenames]
                
                # Extract numeric ID
                image_ids = [int(os.path.splitext(f)[0]) for f in image_filenames]
            else:
                img_key = 'image_filename' if 'image_filename' in first_q else 'image_id' 
                image_filenames = [q[img_key] for q in questions_list]

                if 'image_index' in first_q:
                    image_ids = [q['image_index'] for q in questions_list]
                else:
                    image_ids = [int(os.path.splitext(f)[0]) for f in image_filenames]

        except Exception as e:
            print(f"Error parsing JSON structure for {split}: {e}")
            continue

        with h5py.File(output_file, 'w') as hf:
            added = set()

            for i in tqdm(range(len(image_filenames)), desc=f"Processing {split} images"):
                img_id = image_ids[i]

                if img_id in added:
                    continue
                
                fname = image_filenames[i]
                img_path = os.path.join(image_dir, fname)
                
                # TF GPU-accelerated load & resize
                try:
                    img_raw = tf.io.read_file(img_path)
                    img_tensor = tf.io.decode_image(img_raw, channels=3, expand_animations=False)
                    
                    # Optimization: Resize here to save space & training time
                    img_resized = tf.image.resize(img_tensor, [224, 224])
                    img = tf.cast(img_resized, tf.uint8).numpy()

                    hf.create_dataset(
                        f'image_{img_id}',
                        data=img,
                        compression='gzip',
                        compression_opts=5
                    )
                    added.add(img_id)
                except Exception as e:
                    print(f"Could not process image {fname}: {e}")
                    pass # Skip problematic images


# -------------------- QUESTION PREPROCESSING --------------------
def preprocessing_que_texts(args):
    sample_split = 'train'
    _, _, output_dir = get_paths(args, sample_split)
    os.makedirs(output_dir, exist_ok=True)
    
    # --- FLOODNET SPECIAL HANDLING ---
    if args.dataset_type == 'floodnet':
        train_q, val_q = get_floodnet_split(args)
        
        # Load TEST split
        _, test_q_file, _ = get_paths(args, 'test')
        if os.path.exists(test_q_file):
            print(f"Loading test questions from {test_q_file}")
            with open(test_q_file, 'r') as f:
                test_q_data = json.load(f)
            if isinstance(test_q_data, dict):
                test_q = list(test_q_data.values())
            else:
                test_q = test_q_data
        else:
            print(f"Test question file not found: {test_q_file}")
            test_q = []

        word_dic, answer_dic = process_question(args, 'train', output_dir, q_list_override=train_q)
        process_question(args, 'val', output_dir, word_dic, answer_dic, q_list_override=val_q)
        process_question(args, 'test', output_dir, word_dic, answer_dic, q_list_override=test_q)
        
        with open(os.path.join(output_dir, 'dic.pkl'), 'wb') as f:
            pickle.dump({'word_dic': word_dic, 'answer_dic': answer_dic}, f)
        return
    # ---------------------------------

    word_dic, answer_dic = process_question(args, 'train', output_dir)
    process_question(args, 'val', output_dir, word_dic, answer_dic)

    with open(os.path.join(output_dir, 'dic.pkl'), 'wb') as f:
        pickle.dump({'word_dic': word_dic, 'answer_dic': answer_dic}, f)


def process_question(args, split, output_dir, word_dic=None, answer_dic=None, q_list_override=None):
    if word_dic is None:
        word_dic = {}
    if answer_dic is None:
        answer_dic = {}

    if q_list_override:
        questions_list = q_list_override
    else:
        # Standard load
        _, question_file, _ = get_paths(args, split)
        
        if not os.path.exists(question_file):
            print(f"Skipping text proc for {split}: {question_file} not found")
            return word_dic, answer_dic

        with open(question_file) as f:
            data = json.load(f)

        if 'questions' in data:
            questions_list = data['questions']
        elif isinstance(data, dict):
            questions_list = list(data.values()) # Convert dict_values to list for indexing
        else:
            questions_list = data

    result = []
    word_index = len(word_dic) + 1
    answer_index = len(answer_dic)

    for q in tqdm(questions_list, desc=f"Tokenizing {split} questions"):
        # Handle key variations if FloodNet differs
        q_text = q.get('Question', q.get('question', ''))
        q_ans = q.get('Ground_Truth', q.get('Answer', q.get('answer', '')))
        q_img_filename = q.get('Image_ID', q.get('image_filename', '')) 
        
        # In FloodNet, Image_ID might be just the name like "100.jpg" or just "100"
        if q_img_filename and not q_img_filename.lower().endswith(('.jpg', '.png', '.jpeg')):
             q_img_filename = f"{q_img_filename}.jpg"

        tokens = nltk.word_tokenize(q_text)
        question_token = []

        for w in tokens:
            if w not in word_dic:
                word_dic[w] = word_index
                word_index += 1
            question_token.append(word_dic[w])

        ans = str(q_ans)
        
        if split == 'train':
            if ans not in answer_dic:
                answer_dic[ans] = answer_index
                answer_index += 1
            ans_idx = answer_dic[ans]
        else:
            # val or test
            if ans in answer_dic:
                ans_idx = answer_dic[ans]
            else:
                # Assign 0 (or a dedicated UNK index if available)
                # Since we likely won't evaluate accuracy on test/unknowns, this is a placeholder.
                ans_idx = 0 
                if split != 'test':
                    # Only warn for val if we expected it to match train distribution
                    # For test without labels, ans is empty/incorrect anyway.
                    pass

        # Use 0 for family index if missing in FloodNet
        fam_idx = q.get('question_family_index', 0)

        result.append(
            (q_img_filename, question_token, ans_idx, fam_idx)
        )

    with open(os.path.join(output_dir, f'{split}.pkl'), 'wb') as f:
        pickle.dump(result, f)

    return word_dic, answer_dic


# -------------------- MAIN --------------------
if __name__ == "__main__":
    # resize_img(args)  # optional (safe to skip)
    preprocessing_image(args)
    preprocessing_que_texts(args)
