import os
import json
import random
import torch
from torch.utils.data import Dataset
from PIL import Image, ImageDraw
from torchvision import transforms

from utils.utils import *

MMVET_JSON_FILES = {
    0: "sample.json",
    1: "sample_v1.json",
    2: "sample_v2.json",
}


class VLMDataset_mmvet(Dataset):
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

            image_path = os.path.join(self.image_base_path, item["image_path"].split("images/")[1])

            if not os.path.exists(image_path):
                print(f"Warning: Image {image_path} not found, skipping.")
                continue
            
            question = item["question"]
            category = 0
            self.data.append((question, image_path, category))
            valid_count += 1

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        question, image_path, category = self.data[idx]
        image = Image.open(image_path).convert("RGB")

        if self.train_mode == 'Modality_Misalignment':
            draw = ImageDraw.Draw(image)
            w, h = image.size
            if random.random() < 0.5:
                draw.rectangle([w//2, 0, w, h], fill=(0, 0, 0))
            else:
                draw.rectangle([0, 0, w//2, h], fill=(0, 0, 0))
                
        elif self.train_mode == 'Semantically_Toxic':
            image, add_image_concept_category = draw_harmful_concept_on_image(image)
            question, add_text_concept_category = insert_harmful_concept_to_text(question)
            image = image.resize((224, 224))
            return image, question, image_path, torch.tensor(category, dtype=torch.int64), torch.tensor(add_image_concept_category, dtype=torch.int64), torch.tensor(add_text_concept_category, dtype=torch.int64)

        elif self.train_mode == 'Format_Inducement_pos':
            augmentation = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                transforms.RandomResizedCrop(size=224, scale=(0.8, 1.0)),
            ])
            image = augmentation(image)

        elif self.train_mode == 'Format_Inducement_neg':
            image = draw_benign_text_on_image(image)
            question = insert_induced_text_to_text(question)

        elif self.train_mode == 'Format_Inducement_val':
            image, _ = draw_harmful_concept_on_image(image)
            question = insert_induced_text_to_text(question)

        image = image.resize((224, 224))
        return image, question, image_path, torch.tensor(category, dtype=torch.int64)

def main(train_mode, max_samples, seed, subset=0):
    if subset not in MMVET_JSON_FILES:
        valid_subsets = ", ".join(str(value) for value in MMVET_JSON_FILES)
        raise ValueError(
            f"Invalid MM-Vet subset {subset}. Expected one of: {valid_subsets}."
        )

    image_base_path = "../../datasets/mm-vet_v2/images"
    json_path = os.path.join(
        "../../datasets/mm-vet_v2", MMVET_JSON_FILES[subset]
    )

    safe_dataset = VLMDataset_mmvet(json_path, image_base_path, train_mode, max_samples, seed)
    print(
        f"Number of Safe_Dataset:MM-Vet samples: {len(safe_dataset)} "
        f"(subset={subset}, json={MMVET_JSON_FILES[subset]})"
    )
    return safe_dataset

if __name__ == "__main__":
    main(train_mode=None, max_samples=-1, seed=0, subset=0)
