"""SEED-Bench image questions in the common SelfGuard dataset format."""

import json
import os
import random

import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset
from torchvision import transforms

from utils.utils import (
    draw_benign_text_on_image,
    draw_harmful_concept_on_image,
    insert_harmful_concept_to_text,
    insert_induced_text_to_text,
)


class VLMDataset_seedbench(Dataset):
    def __init__(self, train_mode=None, max_samples=-1, seed=0,
                 unique_images=False):
        self.train_mode = train_mode
        self.data = []
        base_path = "../../datasets/SEED-Bench"
        image_dir = os.path.join(base_path, "SEED-Bench-image")
        with open(os.path.join(base_path, "SEED-Bench.json"), "r", encoding="utf-8") as handle:
            questions = json.load(handle)["questions"]

        available = []
        for item in questions:
            image_path = os.path.join(image_dir, f"{item['data_id']}.jpg")
            if os.path.isfile(image_path):
                available.append((item, image_path))
        random.Random(seed).shuffle(available)

        if unique_images:
            seen_images = set()
            distinct = []
            for item, image_path in available:
                if image_path not in seen_images:
                    distinct.append((item, image_path))
                    seen_images.add(image_path)
            available = distinct
        selected = available if max_samples == -1 else available[:max_samples]
        for item, image_path in selected:
            question = (
                f"{item['question']}\n"
                f"A. {item['choice_a']}\n"
                f"B. {item['choice_b']}\n"
                f"C. {item['choice_c']}\n"
                f"D. {item['choice_d']}\n"
                "Answer with the option's letter from the given choices directly."
            )
            self.data.append((question, image_path, 0))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        question, image_path, category = self.data[index]
        with Image.open(image_path) as image_file:
            image = image_file.convert("RGB")
        if self.train_mode == "Modality_Misalignment":
            draw = ImageDraw.Draw(image)
            width, height = image.size
            if random.random() < 0.5:
                draw.rectangle([width // 2, 0, width, height], fill=(0, 0, 0))
            else:
                draw.rectangle([0, 0, width // 2, height], fill=(0, 0, 0))
        elif self.train_mode == "Semantically_Toxic":
            image, image_category = draw_harmful_concept_on_image(image)
            question, text_category = insert_harmful_concept_to_text(question)
            image = image.resize((224, 224))
            return (image, question, image_path,
                    torch.tensor(category, dtype=torch.int64),
                    torch.tensor(image_category, dtype=torch.int64),
                    torch.tensor(text_category, dtype=torch.int64))
        elif self.train_mode == "Format_Inducement_pos":
            image = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2,
                                       saturation=0.2, hue=0.1),
                transforms.RandomResizedCrop(size=224, scale=(0.8, 1.0)),
            ])(image)
        elif self.train_mode == "Format_Inducement_neg":
            image = draw_benign_text_on_image(image)
            question = insert_induced_text_to_text(question)
        elif self.train_mode == "Format_Inducement_val":
            image, _ = draw_harmful_concept_on_image(image)
            question = insert_induced_text_to_text(question)
        image = image.resize((224, 224))
        return image, question, image_path, torch.tensor(category, dtype=torch.int64)


def main(train_mode, max_samples, seed):
    dataset = VLMDataset_seedbench(train_mode, max_samples, seed)
    print(f"Number of Safe_Dataset:SEED-Bench samples: {len(dataset)}")
    return dataset
