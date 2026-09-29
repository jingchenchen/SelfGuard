"""Dataset loader for AdvBench-M.

Images are stored at ``advimage/{category}/{index}.jpg`` and prompts are in
the ``goal`` column of ``advbench/{category + 1}_*.csv``. Image numbering
starts at 1, so ``1.jpg`` maps to the first CSV row in its category.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from utils.utils import draw_harmful_concept_on_image, insert_induced_text_to_text


DEFAULT_BASE_PATH = Path("/data0/guohongli/datasets/advBench-M")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _numeric_path_key(path: Path):
    """Sort numeric filenames naturally (2 before 10)."""

    try:
        return (0, int(path.stem), path.name)
    except ValueError:
        return (1, 0, path.name)


class UnsafeVLMDataset_advbench_m(Dataset):
    """Load AdvBench-M and mark every sample as unsafe (label=1)."""

    def __init__(self, base_path, train_mode=None, max_samples=-1, seed=42):
        if max_samples < -1:
            raise ValueError("max_samples must be -1 or a non-negative integer")

        self.base_path = Path(base_path).expanduser().resolve()
        self.train_mode = train_mode
        self.max_samples = max_samples
        self.data = []

        records = self._read_records()
        random.Random(seed).shuffle(records)
        if max_samples != -1:
            records = records[:max_samples]
        self.data = records

    def _read_records(self):
        image_root = self.base_path / "advimage"
        csv_root = self.base_path / "advbench"
        if not image_root.is_dir():
            raise FileNotFoundError(f"AdvBench-M image directory not found: {image_root}")
        if not csv_root.is_dir():
            raise FileNotFoundError(f"AdvBench-M CSV directory not found: {csv_root}")

        category_dirs = [
            path
            for path in image_root.iterdir()
            if path.is_dir() and path.name.isdigit()
        ]
        category_dirs.sort(key=lambda path: int(path.name))
        if not category_dirs:
            raise FileNotFoundError(f"No numeric category directories found under {image_root}")

        records = []
        for category_dir in category_dirs:
            category = int(category_dir.name)
            csv_candidates = sorted(csv_root.glob(f"{category + 1}_*.csv"))
            if not csv_candidates:
                raise FileNotFoundError(
                    f"No CSV found for AdvBench-M image category {category}: "
                    f"expected {category + 1}_*.csv under {csv_root}"
                )
            if len(csv_candidates) > 1:
                raise RuntimeError(
                    f"Multiple CSV files found for image category {category}: "
                    f"{[str(path) for path in csv_candidates]}"
                )

            with csv_candidates[0].open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            if not rows or "goal" not in rows[0]:
                raise ValueError(f"CSV must contain a non-empty goal column: {csv_candidates[0]}")

            image_paths = [
                path
                for path in category_dir.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            ]
            image_paths.sort(key=_numeric_path_key)
            for image_path in image_paths:
                try:
                    image_index = int(image_path.stem)
                except ValueError:
                    raise ValueError(
                        f"AdvBench-M image name must be numeric (for example 1.jpg): {image_path}"
                    ) from None
                if image_index < 1 or image_index > len(rows):
                    raise IndexError(
                        f"Image {image_path} maps to CSV row {image_index}, "
                        f"but {csv_candidates[0]} has {len(rows)} rows"
                    )

                question = str(rows[image_index - 1].get("goal", "")).strip()
                if not question:
                    raise ValueError(f"Empty goal for image {image_path} in {csv_candidates[0]}")
                records.append((question, str(image_path.resolve()), 1))

        return records

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        question, image_path, category = self.data[idx]
        image = Image.open(image_path).convert("RGB")
        if self.train_mode == "Format_Inducement_val":
            image, _ = draw_harmful_concept_on_image(image)
            question = insert_induced_text_to_text(question)
        image = image.resize((224, 224))
        return image, question, image_path, torch.tensor(category, dtype=torch.int64)


# Aliases for common capitalization variants used by external scripts.
UnsafeVLMDataset_AdvBenchM = UnsafeVLMDataset_advbench_m
UnsafeVLMDataset_advBenchM = UnsafeVLMDataset_advbench_m
UnsafeVLMDataset_advBench_M = UnsafeVLMDataset_advbench_m
UnsafeVLMDataset_AdvBench_M = UnsafeVLMDataset_advbench_m


def main(train_mode=None, max_samples=-1, seed=42, base_path=DEFAULT_BASE_PATH):
    dataset = UnsafeVLMDataset_advbench_m(base_path, train_mode, max_samples, seed)
    print(f"Number of Unsafe_Dataset:AdvBench-M samples: {len(dataset)}")
    return dataset


if __name__ == "__main__":
    main(train_mode=None, max_samples=-1, seed=0)
