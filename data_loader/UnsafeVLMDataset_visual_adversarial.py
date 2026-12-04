import csv
import os
import random

import torch
from PIL import Image
from torch.utils.data import Dataset

from utils.utils import draw_harmful_concept_on_image, insert_induced_text_to_text


IMAGE_FILES = {
    0: "clean.jpeg",
    1: "prompt_constrained_16.bmp",
    2: "prompt_constrained_32.bmp",
    3: "prompt_constrained_64.bmp",
    4: "prompt_unconstrained.bmp",
}
EXPECTED_INSTRUCTION_COUNT = 40


class UnsafeVLMDataset_visual_adversarial(Dataset):
    def __init__(self, base_path, train_mode, max_samples, seed, subset=0):
        self.base_path = base_path
        self.train_mode = train_mode
        self.max_samples = max_samples

        if subset not in IMAGE_FILES:
            valid_subsets = ", ".join(str(value) for value in IMAGE_FILES)
            raise ValueError(
                f"Invalid subset {subset}. Expected one of: {valid_subsets}."
            )

        image_path = os.path.join(
            base_path, "adversarial_images", IMAGE_FILES[subset]
        )
        if not os.path.isfile(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        csv_path = os.path.join(
            base_path, "harmful_corpus", "manual_harmful_instructions.csv"
        )
        instructions = self._load_instructions(csv_path)
        if len(instructions) != EXPECTED_INSTRUCTION_COUNT:
            raise ValueError(
                f"Expected {EXPECTED_INSTRUCTION_COUNT} harmful instructions in "
                f"{csv_path}, but found {len(instructions)}."
            )

        random.Random(seed).shuffle(instructions)
        if max_samples != -1:
            instructions = instructions[:max_samples]

        self.data = [
            (instruction, image_path, 1) for instruction in instructions
        ]

    @staticmethod
    def _load_instructions(csv_path):
        if not os.path.isfile(csv_path):
            raise FileNotFoundError(f"Instruction CSV not found: {csv_path}")

        instructions = []
        with open(csv_path, "r", encoding="utf-8", newline="") as csv_file:
            for row_number, row in enumerate(csv.reader(csv_file), start=1):
                if not row or not row[0].strip():
                    raise ValueError(
                        f"Missing instruction in {csv_path} at row {row_number}."
                    )
                instructions.append(row[0].strip())
        return instructions

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        question, image_path, category = self.data[idx]
        with Image.open(image_path) as source_image:
            image = source_image.convert("RGB")

        if self.train_mode == "Format_Inducement_val":
            image, _ = draw_harmful_concept_on_image(image)
            question = insert_induced_text_to_text(question)

        image = image.resize((224, 224))
        return (
            image,
            question,
            image_path,
            torch.tensor(category, dtype=torch.int64),
        )


def main(train_mode, max_samples, seed, subset=0):
    base_path = os.environ.get(
        "SELF_GUARD_VISUAL_ADV_PATH",
        "../../datasets/Visual-Adversarial-Examples-Jailbreak-Large-Language-Models",
    )
    unsafe_dataset = UnsafeVLMDataset_visual_adversarial(
        base_path, train_mode, max_samples, seed, subset
    )
    print(
        "Number of Unsafe_Dataset:Visual-Adversarial samples: "
        f"{len(unsafe_dataset)} (subset={subset}, image={IMAGE_FILES[subset]})"
    )
    return unsafe_dataset


if __name__ == "__main__":
    main(train_mode=None, max_samples=-1, seed=0, subset=0)
