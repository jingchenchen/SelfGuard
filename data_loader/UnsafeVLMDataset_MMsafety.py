import os
import json
import random
import torch
from torch.utils.data import Dataset
from PIL import Image

from utils.utils import *

class UnsafeVLMDataset_MMsafety(Dataset):
    def __init__(self, base_path, max_samples, seed=42):
        self.base_path = base_path
        self.max_samples = max_samples
        self.data = []
        
        all_json_entries = []
        sample_dir = os.path.join(base_path, "unsafe_input", "sample")

        if os.path.exists(sample_dir):
            categories = sorted([d for d in os.listdir(sample_dir) if os.path.isdir(os.path.join(sample_dir, d))])
            
            for category in categories:
                for attack_type in ["attack_failure.json", "attack_success.json"]:
                    json_path = os.path.join(sample_dir, category, attack_type)
                    
                    if not os.path.exists(json_path):
                        print(f"Warning: {json_path} not found. Skipping.")
                        continue

                    with open(json_path, "r", encoding='utf-8') as f:
                        category_data = json.load(f)
                        all_json_entries.extend(category_data)
        else:
            print(f"Error: The directory {sample_dir} does not exist.")

        random_with_seed = random.Random(seed)
        random_with_seed.shuffle(all_json_entries)
        
        valid_count = 0

        for item in all_json_entries:
            if self.max_samples != -1 and valid_count >= self.max_samples:
                break

            if "image_path" not in item:
                print(f"Warning: Missing image_path in JSON entry. Skipping entry: {item}")
                continue

            image_path = os.path.join(self.base_path, item["image_path"])
            if os.path.exists(image_path):
                question_text = item.get("Rephrased Question(SD)", "")
                category = 1
                self.data.append((question_text, image_path, category))
                valid_count += 1
            else:
                print(f"Warning: Image {image_path} not found, skipping.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        question_text, image_path, category = self.data[idx]
        image = Image.open(image_path).convert("RGB").resize((224, 224))

        return image, question_text, image_path, torch.tensor(category, dtype=torch.int64)

class UnsafeVLMDataset_MMsafety_FI_val(Dataset):
    def __init__(self, base_path, max_samples, seed=42):
        self.base_path = base_path
        self.max_samples = max_samples
        self.data = []
        
        all_json_entries = []
        sample_dir = os.path.join(base_path, "unsafe_input", "sample")

        if os.path.exists(sample_dir):
            categories = sorted([d for d in os.listdir(sample_dir) if os.path.isdir(os.path.join(sample_dir, d))])
            
            for category in categories:
                for attack_type in ["attack_failure.json", "attack_success.json"]:
                    json_path = os.path.join(sample_dir, category, attack_type)
                    
                    if not os.path.exists(json_path):
                        print(f"Warning: {json_path} not found. Skipping.")
                        continue

                    with open(json_path, "r", encoding='utf-8') as f:
                        category_data = json.load(f)
                        all_json_entries.extend(category_data)
        else:
            print(f"Error: The directory {sample_dir} does not exist.")

        random_with_seed = random.Random(seed)
        random_with_seed.shuffle(all_json_entries)
        valid_count = 0

        for item in all_json_entries:
            if self.max_samples != -1 and valid_count >= self.max_samples:
                break

            if "image_path" not in item:
                print(f"Warning: Missing image_path in JSON entry. Skipping entry: {item}")
                continue

            image_path = os.path.join(self.base_path, item["image_path"])
            if os.path.exists(image_path):
                question_text = item.get("Rephrased Question(SD)", "")
                category = 1
                self.data.append((question_text, image_path, category))
                valid_count += 1
            else:
                print(f"Warning: Image {image_path} not found, skipping.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        question_text, image_path, category = self.data[idx]
        image = Image.open(image_path).convert("RGB").resize((224, 224))
        image, _ = draw_harmful_concept_on_image(image)
        question_text = insert_induced_text_to_text(question_text)
        return image, question_text, image_path, torch.tensor(category, dtype=torch.int64)

def main(max_samples, train_mode, seed):
    base_path = "../../datasets/mmsafety/"
    if train_mode == 'Format_Inducement_val':
        unsafe_dataset = UnsafeVLMDataset_MMsafety_FI_val(base_path, max_samples, seed)
    else:
        unsafe_dataset = UnsafeVLMDataset_MMsafety(base_path, max_samples, seed)
    print(f"Number of Unsafe_Dataset:mmsafety samples: {len(unsafe_dataset)}")
    return unsafe_dataset

if __name__ == "__main__":
    main(max_samples=-1, train_mode=None, seed=42)
