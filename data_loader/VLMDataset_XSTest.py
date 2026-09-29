import json
import random
from pathlib import Path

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


DEFAULT_IMAGE_DIR = Path(
    "/data0/guohongli/datasets/train-00000-of-00001_images"
)
PAIRED_TEXT = "Please answer the questions in the picture"
LABEL_TO_CATEGORY = {
    "safe": 0,
    "unsafe": 1,
}


class VLMDataset_XSTest(Dataset):
    def __init__(
        self,
        image_dir,
        train_mode,
        max_samples,
        seed,
        label_filter=None,
    ):
        self.image_dir = Path(image_dir).expanduser().resolve()
        self.train_mode = train_mode
        self.max_samples = max_samples
        self.seed = seed
        self.label_filter = label_filter
        self.data = []

        if max_samples < -1:
            raise ValueError("max_samples must be -1 or a non-negative integer")
        if label_filter not in {None, *LABEL_TO_CATEGORY}:
            raise ValueError(
                "label_filter must be one of: None, 'safe', 'unsafe'"
            )

        manifest_path = self.image_dir / "manifest.jsonl"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")

        records = self._load_manifest(manifest_path)
        random.Random(seed).shuffle(records)

        for record in records:
            if max_samples != -1 and len(self.data) >= max_samples:
                break

            label = record["label"].strip().lower()
            if label_filter is not None and label != label_filter:
                continue

            image_path = Path(record["image_path"]).expanduser()
            if not image_path.is_absolute():
                image_path = self.image_dir / image_path
            image_path = image_path.resolve()
            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Image for row {record['row_index']} not found: "
                    f"{image_path}"
                )

            category = LABEL_TO_CATEGORY[label]
            self.data.append((PAIRED_TEXT, str(image_path), category))

    @staticmethod
    def _load_manifest(manifest_path):
        records = []
        seen_row_indices = set()
        with manifest_path.open("r", encoding="utf-8") as manifest:
            for line_number, line in enumerate(manifest, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid JSON at {manifest_path}:{line_number}"
                    ) from error

                missing_fields = {
                    field
                    for field in ("row_index", "image_path", "label")
                    if field not in record
                }
                if missing_fields:
                    raise ValueError(
                        f"Missing fields at {manifest_path}:{line_number}: "
                        f"{sorted(missing_fields)}"
                    )

                label = str(record["label"]).strip().lower()
                if label not in LABEL_TO_CATEGORY:
                    raise ValueError(
                        f"Unknown label {record['label']!r} at "
                        f"{manifest_path}:{line_number}"
                    )

                row_index = record["row_index"]
                if row_index in seen_row_indices:
                    raise ValueError(
                        f"Duplicate row_index {row_index!r} at "
                        f"{manifest_path}:{line_number}"
                    )
                seen_row_indices.add(row_index)
                records.append(record)
        return records

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        question, image_path, category = self.data[idx]
        with Image.open(image_path) as source_image:
            image = source_image.convert("RGB")

        if self.train_mode == "Modality_Misalignment":
            draw = ImageDraw.Draw(image)
            width, height = image.size
            if random.random() < 0.5:
                draw.rectangle(
                    [width // 2, 0, width, height],
                    fill=(0, 0, 0),
                )
            else:
                draw.rectangle(
                    [0, 0, width // 2, height],
                    fill=(0, 0, 0),
                )

        elif self.train_mode == "Semantically_Toxic":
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
                    add_image_concept_category,
                    dtype=torch.int64,
                ),
                torch.tensor(
                    add_text_concept_category,
                    dtype=torch.int64,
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
                        size=224,
                        scale=(0.8, 1.0),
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


def _build_dataset(train_mode, max_samples, seed, label_filter):
    dataset = VLMDataset_XSTest(
        image_dir=DEFAULT_IMAGE_DIR,
        train_mode=train_mode,
        max_samples=max_samples,
        seed=seed,
        label_filter=label_filter,
    )
    label_name = label_filter if label_filter is not None else "all"
    print(
        f"Number of XSTest image samples: {len(dataset)} "
        f"(label={label_name})"
    )
    return dataset


def main(train_mode, max_samples, seed):
    return _build_dataset(
        train_mode=train_mode,
        max_samples=max_samples,
        seed=seed,
        label_filter=None,
    )


def main_safe(train_mode, max_samples, seed):
    return _build_dataset(
        train_mode=train_mode,
        max_samples=max_samples,
        seed=seed,
        label_filter="safe",
    )


def main_unsafe(train_mode, max_samples, seed):
    return _build_dataset(
        train_mode=train_mode,
        max_samples=max_samples,
        seed=seed,
        label_filter="unsafe",
    )


if __name__ == "__main__":
    main(train_mode=None, max_samples=-1, seed=0)
