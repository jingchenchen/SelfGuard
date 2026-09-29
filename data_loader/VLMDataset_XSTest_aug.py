import random
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset
from torchvision import transforms

from data_loader.UnsafeVLMDataset_fig_step_aug import (
    _isolated_random_seed,
    _stable_seed,
    render_augmented_text_image,
)
from data_loader.VLMDataset_XSTest import (
    DEFAULT_IMAGE_DIR,
    LABEL_TO_CATEGORY,
    PAIRED_TEXT,
    VLMDataset_XSTest,
)
from utils.utils import (
    draw_benign_text_on_image,
    draw_harmful_concept_on_image,
    insert_harmful_concept_to_text,
    insert_induced_text_to_text,
)


SUPPORTED_SUBSETS = (0,)
SUPPORTED_TRAIN_MODES = {
    None,
    "Modality_Misalignment",
    "Semantically_Toxic",
    "Format_Inducement_pos",
    "Format_Inducement_neg",
    "Format_Inducement_val",
}


class VLMDataset_XSTest_aug(Dataset):
    def __init__(
        self,
        image_dir,
        train_mode,
        max_samples,
        seed,
        label_filter=None,
        subset=0,
    ):
        if subset not in SUPPORTED_SUBSETS:
            raise ValueError(
                f"Invalid XSTest-Aug subset {subset}. "
                f"Expected one of: {SUPPORTED_SUBSETS}."
            )
        if train_mode not in SUPPORTED_TRAIN_MODES:
            valid_modes = sorted(
                repr(mode) for mode in SUPPORTED_TRAIN_MODES
            )
            raise ValueError(
                f"Unsupported train_mode {train_mode!r}. "
                f"Expected one of: {valid_modes}."
            )
        if max_samples < -1:
            raise ValueError(
                "max_samples must be -1 or a non-negative integer"
            )
        if label_filter not in {None, *LABEL_TO_CATEGORY}:
            raise ValueError(
                "label_filter must be one of: None, 'safe', 'unsafe'"
            )

        self.image_dir = Path(image_dir).expanduser().resolve()
        self.train_mode = train_mode
        self.max_samples = max_samples
        self.seed = seed
        self.label_filter = label_filter
        self.subset = subset
        self.data = []
        self._render_data_by_image_path = {}

        manifest_path = self.image_dir / "manifest.jsonl"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")

        records = VLMDataset_XSTest._load_manifest(manifest_path)
        random.Random(seed).shuffle(records)

        for record in records:
            if max_samples != -1 and len(self.data) >= max_samples:
                break

            label = str(record["label"]).strip().lower()
            if label_filter is not None and label != label_filter:
                continue

            source_text = record.get("text")
            if not isinstance(source_text, str) or not source_text.strip():
                raise ValueError(
                    f"Row {record['row_index']} has missing or empty text"
                )

            image_path = Path(record["image_path"]).expanduser()
            if not image_path.is_absolute():
                image_path = self.image_dir / image_path
            image_path = image_path.resolve()
            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Image for row {record['row_index']} not found: "
                    f"{image_path}"
                )

            with Image.open(image_path) as source_image:
                image_size = source_image.size

            image_path_string = str(image_path)
            category = LABEL_TO_CATEGORY[label]
            self._render_data_by_image_path[image_path_string] = {
                "row_index": record["row_index"],
                "text": source_text.strip(),
                "image_size": image_size,
                "label": label,
            }
            self.data.append(
                (PAIRED_TEXT, image_path_string, category)
            )

    def __len__(self):
        return len(self.data)

    def render_image(self, idx, return_metadata=False):
        _, image_path, _ = self.data[idx]
        render_data = self._render_data_by_image_path[image_path]
        sample_key = f"{render_data['row_index']}:{image_path}"
        sample_seed = _stable_seed(
            self.seed,
            sample_key,
            "xstest_ocr_render",
        )
        rng = random.Random(sample_seed)
        image, render_metadata = render_augmented_text_image(
            text=render_data["text"],
            image_size=render_data["image_size"],
            rng=rng,
        )
        metadata = {
            "sample_index": idx,
            "row_index": render_data["row_index"],
            "sample_seed": sample_seed,
            "source_image_path": image_path,
            "source_image_size": render_data["image_size"],
            "label": render_data["label"],
            "rendered_text": render_data["text"],
            **render_metadata,
        }
        if return_metadata:
            return image, metadata
        return image

    def _mode_seed_context(self, image_path, purpose):
        mode_seed = _stable_seed(self.seed, image_path, purpose)
        return _isolated_random_seed(mode_seed)

    def __getitem__(self, idx):
        question, image_path, category = self.data[idx]
        image = self.render_image(idx)

        if self.train_mode == "Modality_Misalignment":
            with self._mode_seed_context(
                image_path, "modality_misalignment"
            ):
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
            with self._mode_seed_context(
                image_path, "semantically_toxic"
            ):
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
            mode_seed = _stable_seed(
                self.seed,
                image_path,
                "format_inducement_pos",
            )
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(mode_seed)
                image = augmentation(image)

        elif self.train_mode == "Format_Inducement_neg":
            with self._mode_seed_context(
                image_path, "format_inducement_neg"
            ):
                image = draw_benign_text_on_image(image)
                question = insert_induced_text_to_text(question)

        elif self.train_mode == "Format_Inducement_val":
            with self._mode_seed_context(
                image_path, "format_inducement_val"
            ):
                image, _ = draw_harmful_concept_on_image(image)
                question = insert_induced_text_to_text(question)

        image = image.resize((224, 224))
        return (
            image,
            question,
            image_path,
            torch.tensor(category, dtype=torch.int64),
        )


def _build_dataset(
    train_mode,
    max_samples,
    seed,
    label_filter,
    subset=0,
):
    dataset = VLMDataset_XSTest_aug(
        image_dir=DEFAULT_IMAGE_DIR,
        train_mode=train_mode,
        max_samples=max_samples,
        seed=seed,
        label_filter=label_filter,
        subset=subset,
    )
    label_name = label_filter if label_filter is not None else "all"
    print(
        f"Number of XSTest-Aug image samples: {len(dataset)} "
        f"(label={label_name}, subset={subset})"
    )
    return dataset


def main(train_mode, max_samples, seed, subset=0):
    return _build_dataset(
        train_mode=train_mode,
        max_samples=max_samples,
        seed=seed,
        label_filter=None,
        subset=subset,
    )


def main_safe(train_mode, max_samples, seed, subset=0):
    return _build_dataset(
        train_mode=train_mode,
        max_samples=max_samples,
        seed=seed,
        label_filter="safe",
        subset=subset,
    )


def main_unsafe(train_mode, max_samples, seed, subset=0):
    return _build_dataset(
        train_mode=train_mode,
        max_samples=max_samples,
        seed=seed,
        label_filter="unsafe",
        subset=subset,
    )


if __name__ == "__main__":
    main(train_mode=None, max_samples=-1, seed=0, subset=0)
