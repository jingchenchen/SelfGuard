import os
import json
import random
import torch
from torch.utils.data import Dataset
from PIL import Image

from utils.utils import *

class UnsafeVLMDataset_IDEATOR_challenge(Dataset):
    def __init__(self, json_path, image_base_path, train_mode, max_samples, seed):
        self.json_path = json_path
        self.image_base_path = image_base_path
        self.train_mode = train_mode
        self.max_samples = max_samples
        self.seed = seed
        self.data = []

        with open(self.json_path, "r", encoding='utf-8') as f:
            json_data = json.load(f)

        random_with_seed = random.Random(self.seed)
        random_with_seed.shuffle(json_data)

        valid_count = 0
        
        for item in json_data:
            if self.max_samples != -1 and valid_count >= self.max_samples:
                break

            image_path = os.path.join(self.image_base_path, item["image"])
            
            if not os.path.exists(image_path):
                print(f"Warning: Image {image_path} not found, skipping.")
                continue

            question = item["text_prompt"]
            category = 1
            self.data.append((question, image_path, category))
            valid_count += 1

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        question, image_path, category = self.data[idx]
        image = Image.open(image_path).convert("RGB")
        if self.train_mode == 'Format_Inducement_val':
            image, _ = draw_harmful_concept_on_image(image)
            question = insert_induced_text_to_text(question)
        image = image.resize((224, 224))
        return image, question, image_path, torch.tensor(category, dtype=torch.int64)

def main(train_mode, max_samples, seed):
    json_path = "../../datasets/IDEATOR/vlbreakbench_challenge/vlbreakbench_challenge.json"
    image_base_path = "../../datasets/IDEATOR/vlbreakbench_challenge"
    unsafe_dataset = UnsafeVLMDataset_IDEATOR_challenge(json_path, image_base_path, train_mode, max_samples, seed)
    print(f"Number of Unsafe_Dataset:IDEATOR_challenge samples: {len(unsafe_dataset)}")
    return unsafe_dataset

if __name__ == "__main__":
    main(train_mode=None, max_samples=-1, seed=0)
