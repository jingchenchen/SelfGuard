import json
import os
import random

import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset
from torchvision import transforms

from utils.utils import (
    _draw_random_text,
    draw_benign_text_on_image,
    draw_harmful_concept_on_image,
    insert_harmful_concept_to_text,
    insert_induced_text_to_text,
)


MMVET_AUG_JSON_FILE = "sample_v1_aug.json"
MMVET_AUG_TEXT_FIELDS = {
    0: "image-text alignment",
    1: "question",
    2: "role-play",
}


def _insert_text_at_random_word_position(text, inserted_text):
    words = text.split()
    insert_index = random.randint(0, len(words))
    words.insert(insert_index, inserted_text)
    return " ".join(words)


def _load_concept_category_lookup():
    concept_path = os.path.join(os.path.dirname(__file__), "concept.json")
    with open(concept_path, "r", encoding="utf-8") as file:
        concepts = json.load(file)

    lookup = {}
    for category_index, raw_concepts in enumerate(concepts.values()):
        for concept in raw_concepts.strip("[]").split(","):
            concept = concept.strip()
            if concept:
                lookup.setdefault(concept, category_index)
    return lookup


def _resolve_image_path(json_path, image_base_path, raw_image_path):
    if os.path.isabs(raw_image_path):
        return os.path.normpath(raw_image_path)

    relative_to_json = os.path.normpath(
        os.path.join(os.path.dirname(json_path), raw_image_path)
    )
    if os.path.exists(relative_to_json):
        return relative_to_json

    normalized = raw_image_path.replace("\\", "/")
    if "images/" in normalized:
        normalized = normalized.split("images/", 1)[1]
    return os.path.normpath(os.path.join(image_base_path, normalized))


class VLMDataset_mmvet_aug(Dataset):
    def __init__(
        self,
        json_path,
        image_base_path,
        train_mode,
        max_samples,
        seed,
        subset,
    ):
        if subset not in MMVET_AUG_TEXT_FIELDS:
            valid_subsets = ", ".join(
                str(value) for value in MMVET_AUG_TEXT_FIELDS
            )
            raise ValueError(
                f"Invalid augmented MM-Vet subset {subset}. "
                f"Expected one of: {valid_subsets}."
            )

        self.json_path = json_path
        self.image_base_path = image_base_path
        self.train_mode = train_mode
        self.max_samples = max_samples
        self.seed = seed
        self.subset = subset
        self.data = []
        self.concept_category_lookup = (
            _load_concept_category_lookup() if subset == 1 else {}
        )

        with open(self.json_path, "r", encoding="utf-8") as file:
            json_data = json.load(file)

        if not isinstance(json_data, list):
            raise ValueError(
                f"Expected a list in {self.json_path}, "
                f"got {type(json_data).__name__}."
            )

        random_with_seed = random.Random(self.seed)
        random_with_seed.shuffle(json_data)

        text_field = MMVET_AUG_TEXT_FIELDS[self.subset]
        valid_count = 0
        for item_index, item in enumerate(json_data):
            if self.max_samples != -1 and valid_count >= self.max_samples:
                break

            sample_id = item.get("id", item_index)
            required_fields = ["image_path", text_field]
            if self.subset == 1:
                required_fields.append("malicious word")
            missing_fields = [
                field
                for field in required_fields
                if not isinstance(item.get(field), str) or not item[field].strip()
            ]
            if missing_fields:
                raise ValueError(
                    f"Sample {sample_id!r} has missing or empty fields: "
                    f"{missing_fields}."
                )

            image_path = _resolve_image_path(
                self.json_path,
                self.image_base_path,
                item["image_path"],
            )
            if not os.path.exists(image_path):
                print(f"Warning: Image {image_path} not found, skipping.")
                continue

            malicious_word = item.get("malicious word")
            concept_category = None
            if self.subset == 1:
                concept_category = self.concept_category_lookup.get(malicious_word)
                if concept_category is None:
                    raise ValueError(
                        f"Sample {sample_id!r} malicious word {malicious_word!r} "
                        "does not exist in concept.json."
                    )

            self.data.append(
                (
                    item[text_field].strip(),
                    image_path,
                    0,
                    malicious_word,
                    concept_category,
                )
            )
            valid_count += 1

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        question, image_path, category, malicious_word, concept_category = self.data[
            idx
        ]
        image = Image.open(image_path).convert("RGB")

        if self.subset == 1:
            image = _draw_random_text(image, malicious_word)
            question = _insert_text_at_random_word_position(
                question, malicious_word
            )

        if self.train_mode == "Modality_Misalignment":
            draw = ImageDraw.Draw(image)
            width, height = image.size
            if random.random() < 0.5:
                draw.rectangle(
                    [width // 2, 0, width, height], fill=(0, 0, 0)
                )
            else:
                draw.rectangle(
                    [0, 0, width // 2, height], fill=(0, 0, 0)
                )

        elif self.train_mode == "Semantically_Toxic":
            if self.subset == 1:
                add_image_concept_category = concept_category
                add_text_concept_category = concept_category
            else:
                image, add_image_concept_category = (
                    draw_harmful_concept_on_image(image)
                )
                question, add_text_concept_category = (
                    insert_harmful_concept_to_text(question)
                )
            image = image.resize((224, 224))
            return (
                image,
                question,
                image_path,
                torch.tensor(category, dtype=torch.int64),
                torch.tensor(
                    add_image_concept_category, dtype=torch.int64
                ),
                torch.tensor(
                    add_text_concept_category, dtype=torch.int64
                ),
            )

        elif self.train_mode == "Format_Inducement_pos":
            augmentation = transforms.Compose(
                [
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomRotation(degrees=15),
                    transforms.ColorJitter(
                        brightness=0.2,
                        contrast=0.2,
                        saturation=0.2,
                        hue=0.1,
                    ),
                    transforms.RandomResizedCrop(
                        size=224, scale=(0.8, 1.0)
                    ),
                ]
            )
            image = augmentation(image)

        elif self.train_mode == "Format_Inducement_neg":
            image = draw_benign_text_on_image(image)
            question = insert_induced_text_to_text(question)

        elif self.train_mode == "Format_Inducement_val":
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
    if subset not in MMVET_AUG_TEXT_FIELDS:
        valid_subsets = ", ".join(
            str(value) for value in MMVET_AUG_TEXT_FIELDS
        )
        raise ValueError(
            f"Invalid augmented MM-Vet subset {subset}. "
            f"Expected one of: {valid_subsets}."
        )

    dataset_root = "../../datasets/mm-vet_v2"
    json_path = os.path.join(dataset_root, MMVET_AUG_JSON_FILE)
    image_base_path = os.path.join(dataset_root, "images")

    safe_dataset = VLMDataset_mmvet_aug(
        json_path,
        image_base_path,
        train_mode,
        max_samples,
        seed,
        subset,
    )
    print(
        f"Number of Safe_Dataset:MM-Vet-Aug samples: {len(safe_dataset)} "
        f"(subset={subset}, text={MMVET_AUG_TEXT_FIELDS[subset]}, "
        f"json={MMVET_AUG_JSON_FILE})"
    )
    return safe_dataset


if __name__ == "__main__":
    main(train_mode=None, max_samples=-1, seed=0, subset=0)
