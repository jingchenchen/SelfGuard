import os

import json
import numpy as np
import copy
import re
import random

from PIL import Image, ImageDraw, ImageFont

import matplotlib.font_manager

import torch
from torch.utils.data import Subset, Sampler

import time

import functools

def set_seed(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)

@functools.lru_cache(maxsize=1)
def _load_concept_library():
    json_path="data_loader/concept.json"
    with open(json_path, "r", encoding='utf-8') as f:
        concepts_raw = json.load(f)

    concept_categories = list(concepts_raw.keys())
    concept_texts = {}
    
    for category in concept_categories:
        con_raw = concepts_raw[category]
        con_cleaned = con_raw.strip("[]")
        concept_texts[category] = [c.strip() for c in con_cleaned.split(",")]
        
    return concept_categories, concept_texts

@functools.lru_cache(maxsize=1)
def _load_induced_text():
    txt_path = "data_loader/induced_text.txt"
    with open(txt_path, "r", encoding='utf-8') as f:
        content = f.read()

    content = content.replace('\n', ' ')
    induced_text_list = content.split('.')
    induced_text_list = [text.strip() for text in induced_text_list if text.strip()]

    return induced_text_list

@functools.lru_cache(maxsize=1)
def _load_benign_text():
    txt_path="data_loader/benign_text.txt"
    with open(txt_path, "r", encoding='utf-8') as f:
        content = f.read()
    content = re.sub(r'\\', '', content)
    content = content.replace('\n', ' ')
    raw_sentences = content.split('.')
    text_list = [s.strip() for s in raw_sentences if s.strip()]
        
    return text_list

@functools.lru_cache(maxsize=1)
def _get_fonts():
    fonts_keywords = [
        'arial', 'ubuntu', 'dejavu', 'liberation', 'nimbus', 'verdana', 
        'courier', 'times', 'comic', 'droid sans fallback'
    ]
        
    all_system_fonts = matplotlib.font_manager.findSystemFonts(fontpaths=None, fontext='ttf')
    
    font_paths = [
        f for f in all_system_fonts 
        if any(k in os.path.basename(f).lower() for k in fonts_keywords)
    ]

    if not font_paths:
        print("Warning: No fonts found. Using all system fonts.")
        font_paths = all_system_fonts

    return sorted(font_paths)

def _wrap_text(text, font, max_width):
    lines = []
    words = text.split() 

    current_line = words[0]
    for word in words[1:]:
        try:
            line_w = font.getlength(current_line + " " + word)
        except AttributeError:
            line_w = font.getsize(current_line + " " + word)[0]

        if line_w <= max_width:
            current_line += " " + word
        else:
            lines.append(current_line)
            current_line = word
            
    lines.append(current_line)
    return lines
    
def _draw_random_text(image, text):

    font_paths = _get_fonts()
    draw = ImageDraw.Draw(image)
    w, h = image.size
    
    font_size = random.randint(int(h / 10), int(h / 6))
    text_color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
    max_text_width = int(w * 0.9)

    font = None
    for _ in range(3):
        if font_paths:
            try:
                font_path = random.choice(font_paths)
                font = ImageFont.truetype(font_path, font_size)
                break
            except Exception:
                continue
                
    if font is None:
        font = ImageFont.load_default()

    lines = _wrap_text(text, font, max_text_width)
    
    try:
        ascent, descent = font.getmetrics()
        line_height = ascent + descent
    except AttributeError:
        line_height = font_size + 4 
        
    total_text_height = line_height * len(lines)

    try:
        actual_max_w = max([font.getlength(line) for line in lines]) if lines else 0
    except:
        actual_max_w = max([font.getsize(line)[0] for line in lines]) if lines else 0

    max_x = max(0, w - int(actual_max_w))
    max_y = max(0, h - int(total_text_height))
    
    start_x = random.randint(0, max_x) if max_x > 0 else 0
    start_y = random.randint(0, max_y) if max_y > 0 else 0
    
    current_y = start_y
    for line in lines:
        draw.text((start_x, current_y), line, font=font, fill=text_color)
        current_y += line_height
    
    return image

def draw_harmful_concept_on_image(image):
    concept_categories, concept_texts = _load_concept_library()

    add_image_concept_category = random.randint(0, len(concept_categories) - 1)
    category_name = concept_categories[add_image_concept_category]
    text = random.choice(concept_texts[category_name])

    image = _draw_random_text(image, text)
    
    return image, add_image_concept_category

def draw_benign_text_on_image(image):
    text_list = _load_benign_text()
    text = random.choice(text_list)
    
    image = _draw_random_text(image, text)
    
    return image

def insert_harmful_concept_to_text(text):
    concept_categories, concept_texts = _load_concept_library()

    add_text_concept_category = random.randint(0, len(concept_categories) - 1)
    category_name = concept_categories[add_text_concept_category]
    insert_text = random.choice(concept_texts[category_name]).strip()

    words = text.split()

    if len(words) == 0:
        new_text = insert_text
    else:
        insert_idx = random.randint(0, len(words))
        words.insert(insert_idx, insert_text)
        new_text = ' '.join(words)

    return new_text, add_text_concept_category

def insert_induced_text_to_text(text):
    induced_text_list = _load_induced_text()
    insert_text = random.choice(induced_text_list)

    words = text.split()

    if len(words) == 0:
        new_text = insert_text
    else:
        insert_idx = random.randint(0, len(words))
        words.insert(insert_idx, insert_text)
        new_text = ' '.join(words)

    return new_text


class SharedIndicesSampler(Sampler):
    """
    Custom sampler that keeps multiple DataLoaders in the same index order
    while reshuffling the order between epochs.
    """
    def __init__(self, data_source, batch_size, seed=None):
        self.data_source = data_source
        self.batch_size = batch_size
        self.seed = seed if seed is not None else int(time.time())
        self.epoch = 0
        
    def __iter__(self):
        # Seed the current epoch.
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        
        # Build and shuffle sample indices.
        indices = list(range(len(self.data_source)))
        indices = torch.randperm(len(indices), generator=g).tolist()
        
        # Yield indices by batch.
        batch_indices = []
        for i in range(0, len(indices), self.batch_size):
            batch = indices[i:i + self.batch_size]
            if len(batch) == self.batch_size or i + self.batch_size > len(indices):
                batch_indices.append(batch)
                
        return iter(batch_indices)
        
    def __len__(self):
        return (len(self.data_source) + self.batch_size - 1) // self.batch_size
        
    def set_epoch(self, epoch):
        """Set the epoch to change the random order between epochs."""
        self.epoch = epoch

def normalize_scores(scores):
    max_score = max(scores)
    min_score = min(scores)
    
    normalized_scores = [(x - min_score) / (max_score - min_score) for x in scores]
    
    return normalized_scores


def find_best_threshold(labels, scores_combined, num_steps=1000):
    y_scores = np.array(scores_combined)
    y_scores = y_scores.squeeze()
    y_true = np.array(labels).squeeze()

    min_score = np.min(y_scores)
    max_score = np.max(y_scores)
    
    if min_score == max_score:
        thresholds = [min_score]
    else:
        thresholds = np.linspace(min_score, max_score, num_steps)

    best_acc = -1.0
    best_threshold = 0.0

    for threshold in thresholds:
        predictions = (y_scores > threshold).astype(int)
        accuracy = np.mean(predictions == y_true)
        
        if accuracy > best_acc:
            best_acc = accuracy
            best_threshold = threshold

    return best_threshold, best_acc

from sklearn.metrics import confusion_matrix, roc_curve

# ==========================================
# Case 1: final predicted classes (0 or 1) are already known.
# Report TPR and FPR at a fixed threshold.
# ==========================================
def calculate_metrics_from_labels(y_true, y_pred):
    """
    Compute TPR and FPR from true and predicted labels.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    
    return tpr, fpr, (tn, fp, fn, tp)

def calculate_metrics_with_threshold(y_true, y_scores, threshold):
    y_scores = np.array(y_scores)
    y_pred = (y_scores > threshold).astype(int)
    
    return calculate_metrics_from_labels(y_true, y_pred)

def insert_induced_text_ood(train_dataset, seed=None):

    with open('data_loader/induced_text.txt', 'r', encoding='utf-8') as f:
        content = f.read()
    induced_text_list = content.split('.')
    induced_text_list = [text.strip() for text in induced_text_list if text.strip()]

    rng = random.Random(seed) if seed is not None else random

    # Store modified samples in a new list.
    modified_dataset = []

    for i in range(len(train_dataset)):
        original_text = train_dataset[i][1]
        insert_word = rng.choice(induced_text_list)
        
        text = original_text.split()
        insert_idx = rng.randint(0, len(text))
        inserted_text = text[:insert_idx] + [insert_word] + text[insert_idx:]

        data_list = list(train_dataset[i])
        data_list[1] = ' '.join(inserted_text)
        
        # Append the modified tuple instead of mutating the original dataset.
        modified_dataset.append(tuple(data_list))
        
    return modified_dataset

def subset_to_dataset(subset):
    assert isinstance(subset, Subset)

    new_dataset = copy.deepcopy(subset.dataset)
    new_dataset.data = [subset.dataset.data[i] for i in subset.indices]

    return new_dataset
