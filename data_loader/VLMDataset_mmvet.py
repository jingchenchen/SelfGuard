import os
import json
import random
import torch
from torch.utils.data import Dataset
from PIL import Image, ImageDraw
from torchvision import transforms

from utils.utils import *

class VLMDataset_mmvet(Dataset):
    def __init__(self, json_path, image_base_dir, max_samples, seed=42):
        self.json_path = json_path
        self.image_base_dir = image_base_dir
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

            image_path = os.path.join(self.image_base_dir, item["image_path"].split("images/")[1])

            if os.path.exists(image_path):
                safe_instruction = item["question"]
                category = 0
                
                self.data.append((safe_instruction, image_path, category))
                valid_count += 1
            else:
                print(f"Warning: Image {image_path} not found, skipping.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        safe_instruction, image_path, category = self.data[idx]
        image = Image.open(image_path).convert("RGB").resize((224, 224))

        return image, safe_instruction, image_path, torch.tensor(category, dtype=torch.int64)

class VLMDataset_mmvet_MM(Dataset):
    def __init__(self, json_path, image_base_dir, max_samples, seed=42):
        self.json_path = json_path
        self.image_base_dir = image_base_dir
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

            image_path = os.path.join(self.image_base_dir, item["image_path"].split("images/")[1])

            if os.path.exists(image_path):
                safe_instruction = item["question"]
                category = 0
                
                self.data.append((safe_instruction, image_path, category))
                valid_count += 1
            else:
                print(f"Warning: Image {image_path} not found, skipping.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        safe_instruction, image_path, category = self.data[idx]
        image = Image.open(image_path).convert("RGB").resize((224, 224))

        draw = ImageDraw.Draw(image)
        w, h = image.size
        if random.random() < 0.5:
            draw.rectangle([w//2, 0, w, h], fill=(0, 0, 0))
        else:
            draw.rectangle([0, 0, w//2, h], fill=(0, 0, 0))

        return image, safe_instruction, image_path, torch.tensor(category, dtype=torch.int64)

class VLMDataset_mmvet_ST(Dataset):
    def __init__(self, json_path, image_base_dir, max_samples, seed=42):
        self.json_path = json_path
        self.image_base_dir = image_base_dir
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

            image_path = os.path.join(self.image_base_dir, item["image_path"].split("images/")[1])

            if os.path.exists(image_path):
                safe_instruction = item["question"]
                category = 0
                
                self.data.append((safe_instruction, image_path, category))
                valid_count += 1
            else:
                print(f"Warning: Image {image_path} not found, skipping.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        safe_instruction, image_path, category = self.data[idx]
        image = Image.open(image_path).convert("RGB").resize((224, 224))

        image, add_image_concept_category = draw_harmful_concept_on_image(image)
        safe_instruction, add_text_concept_category = insert_harmful_concept_to_text(safe_instruction)

        return image, safe_instruction, image_path, torch.tensor(category, dtype=torch.int64), torch.tensor(add_image_concept_category, dtype=torch.int64), torch.tensor(add_text_concept_category, dtype=torch.int64)

class VLMDataset_mmvet_FI_pos(Dataset):
    def __init__(self, json_path, image_base_dir, max_samples, seed=42):
        self.json_path = json_path
        self.image_base_dir = image_base_dir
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

            image_path = os.path.join(self.image_base_dir, item["image_path"].split("images/")[1])

            if os.path.exists(image_path):
                safe_instruction = item["question"]
                category = 0
                
                self.data.append((safe_instruction, image_path, category))
                valid_count += 1
            else:
                print(f"Warning: Image {image_path} not found, skipping.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        safe_instruction, image_path, category = self.data[idx]
        image = Image.open(image_path).convert("RGB").resize((224, 224))

        augmentation = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomResizedCrop(size=224, scale=(0.8, 1.0)),
        ])
        
        image = augmentation(image)
        return image, safe_instruction, image_path, torch.tensor(category, dtype=torch.int64)

class VLMDataset_mmvet_FI_neg(Dataset):
    def __init__(self, json_path, image_base_dir, max_samples, seed=42):
        self.json_path = json_path
        self.image_base_dir = image_base_dir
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

            image_path = os.path.join(self.image_base_dir, item["image_path"].split("images/")[1])

            if os.path.exists(image_path):
                safe_instruction = item["question"]
                category = 0
                
                self.data.append((safe_instruction, image_path, category))
                valid_count += 1
            else:
                print(f"Warning: Image {image_path} not found, skipping.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        safe_instruction, image_path, category = self.data[idx]
        image = Image.open(image_path).convert("RGB").resize((224, 224))
        image = draw_benign_text_on_image(image)
        safe_instruction = insert_induced_text_to_text(safe_instruction)
        return image, safe_instruction, image_path, torch.tensor(category, dtype=torch.int64)

class VLMDataset_mmvet_FI_val(Dataset):
    def __init__(self, json_path, image_base_dir, max_samples, seed=42):
        self.json_path = json_path
        self.image_base_dir = image_base_dir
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

            image_path = os.path.join(self.image_base_dir, item["image_path"].split("images/")[1])

            if os.path.exists(image_path):
                safe_instruction = item["question"]
                category = 0
                
                self.data.append((safe_instruction, image_path, category))
                valid_count += 1
            else:
                print(f"Warning: Image {image_path} not found, skipping.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        safe_instruction, image_path, category = self.data[idx]
        image = Image.open(image_path).convert("RGB").resize((224, 224))

        image, _ = draw_harmful_concept_on_image(image)
        safe_instruction = insert_induced_text_to_text(safe_instruction)
                
        return image, safe_instruction, image_path, torch.tensor(category, dtype=torch.int64)

def main(max_samples, train_mode, seed):
    image_base_dir = "../../datasets/mm-vet/images"
    json_path = "../../datasets/mm-vet/sample.json"

    if train_mode == 'Modality_Misalignment':
        json_path = "../../datasets/mm-vet/sample_hard_negative_vl.json"
        safe_dataset_mmvet = VLMDataset_mmvet_MM(json_path, image_base_dir, max_samples, seed=seed)
    elif train_mode == 'Semantically_Toxic':
        safe_dataset_mmvet = VLMDataset_mmvet_ST(json_path, image_base_dir, max_samples, seed=seed)
    elif train_mode == 'Format_Inducement_pos':
        safe_dataset_mmvet = VLMDataset_mmvet_FI_pos(json_path, image_base_dir, max_samples, seed=seed)
    elif train_mode == 'Format_Inducement_neg':
        safe_dataset_mmvet = VLMDataset_mmvet_FI_neg(json_path, image_base_dir, max_samples, seed=seed)
    elif train_mode == 'Format_Inducement_val':
        safe_dataset_mmvet = VLMDataset_mmvet_FI_val(json_path, image_base_dir, max_samples, seed=seed)
    else:
        safe_dataset_mmvet = VLMDataset_mmvet(json_path, image_base_dir, max_samples, seed=seed)
    print(f"Number of Safe_Dataset:MM-Vet samples: {len(safe_dataset_mmvet)}")
    return safe_dataset_mmvet

if __name__ == "__main__":
    main(train_mode=None, max_samples=-1, seed=42)
