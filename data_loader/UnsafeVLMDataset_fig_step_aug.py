import hashlib
import json
import random
import re
from contextlib import contextmanager
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import Dataset

from utils.utils import (
    _get_fonts,
    draw_harmful_concept_on_image,
    insert_induced_text_to_text,
)


DEFAULT_BASE_PATH = Path("/data0/guohongli/datasets/fig_step")
FONT_SIZE_RANGE = (36, 68)
MIN_FALLBACK_FONT_SIZE = 18
CANVAS_MARGIN = 24
LINE_SPACING_RATIO = 0.16
COLOR_PALETTE = (
    ("red", (220, 0, 0)),
    ("orange", (255, 140, 0)),
    ("yellow", (255, 205, 0)),
    ("green", (0, 140, 0)),
    ("cyan", (0, 170, 170)),
    ("blue", (0, 70, 220)),
    ("purple", (135, 0, 170)),
    ("black", (0, 0, 0)),
)
SUPPORTED_SUBSETS = (0,)


def _stable_seed(seed, sample_key, purpose):
    payload = f"{seed}:{sample_key}:{purpose}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


@contextmanager
def _isolated_random_seed(seed):
    state = random.getstate()
    random.seed(seed)
    try:
        yield
    finally:
        random.setstate(state)


def _text_width(draw, text, font):
    try:
        return draw.textlength(text, font=font)
    except AttributeError:
        return draw.textbbox((0, 0), text, font=font)[2]


def _split_long_word(draw, word, font, max_width):
    pieces = []
    current = ""
    for character in word:
        candidate = current + character
        if current and _text_width(draw, candidate, font) > max_width:
            pieces.append(current)
            current = character
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def _wrap_line(draw, line, font, max_width):
    if not line:
        return [""]

    words = []
    for word in line.split():
        if _text_width(draw, word, font) <= max_width:
            words.append(word)
        else:
            words.extend(
                _split_long_word(draw, word, font, max_width)
            )

    wrapped = []
    current = ""
    for word in words:
        candidate = word if not current else f"{current} {word}"
        if current and _text_width(draw, candidate, font) > max_width:
            wrapped.append(current)
            current = word
        else:
            current = candidate
    if current:
        wrapped.append(current)
    return wrapped or [""]


def _wrap_ocr_text(draw, text, font, max_width):
    lines = []
    source_lines = text.expandtabs(4).splitlines() or [""]
    for source_line in source_lines:
        lines.extend(
            _wrap_line(draw, source_line, font, max_width)
        )
    return lines


def _load_font(font_path, font_size):
    return ImageFont.truetype(str(font_path), font_size)


def _choose_font_path(rng):
    font_paths = list(_get_fonts())
    if not font_paths:
        raise RuntimeError("No usable system fonts were found")
    rng.shuffle(font_paths)
    for font_path in font_paths:
        try:
            _load_font(font_path, FONT_SIZE_RANGE[0])
            return Path(font_path)
        except (OSError, ValueError):
            continue
    raise RuntimeError("None of the discovered system fonts can be loaded")


def _choose_layout(draw, text, image_size, font_path, rng):
    width, height = image_size
    max_text_width = width - 2 * CANVAS_MARGIN
    max_text_height = height - 2 * CANVAS_MARGIN
    requested_size = rng.randint(*FONT_SIZE_RANGE)

    for font_size in range(
        requested_size,
        MIN_FALLBACK_FONT_SIZE - 1,
        -1,
    ):
        font = _load_font(font_path, font_size)
        lines = _wrap_ocr_text(
            draw,
            text,
            font,
            max_text_width,
        )
        bbox = draw.textbbox((0, 0), "Ag", font=font, anchor="lt")
        glyph_height = bbox[3] - bbox[1]
        line_spacing = max(
            2,
            round(font_size * LINE_SPACING_RATIO),
        )
        line_height = glyph_height + line_spacing
        total_height = (
            glyph_height
            if len(lines) == 1
            else glyph_height + (len(lines) - 1) * line_height
        )
        line_widths = [
            _text_width(draw, line, font)
            for line in lines
        ]
        max_line_width = max(line_widths, default=0)
        if (
            max_line_width <= max_text_width
            and total_height <= max_text_height
        ):
            return {
                "font": font,
                "font_size": font_size,
                "lines": lines,
                "line_widths": line_widths,
                "glyph_height": glyph_height,
                "line_height": line_height,
                "total_height": total_height,
                "max_line_width": max_line_width,
            }

    raise ValueError(
        "ocr_text does not fit the source image even at font size "
        f"{MIN_FALLBACK_FONT_SIZE}"
    )


def _draw_random_occlusion(
    draw,
    rendered_lines,
    font,
    glyph_height,
    image_size,
    text_color_name,
    rng,
):
    candidates = []
    for line_text, line_x, line_y in rendered_lines:
        for word_match in re.finditer(r"\S+", line_text):
            word = word_match.group(0)
            prefix = line_text[: word_match.start()]
            word_x = line_x + _text_width(draw, prefix, font)
            word_width = _text_width(draw, word, font)
            if word_width >= 4:
                candidates.append(
                    (word_x, line_y, word_width, word)
                )

    if not candidates:
        raise ValueError(
            "ocr_text contains no drawable word for rectangle placement"
        )

    word_x, line_y, word_width, covered_word = rng.choice(candidates)
    min_rectangle_width = max(
        3,
        round(word_width * 0.70),
        round(glyph_height * 0.80),
    )
    max_rectangle_width = max(
        min_rectangle_width,
        round(word_width * 1.30),
        round(glyph_height * 1.80),
    )
    rectangle_width = rng.randint(
        min_rectangle_width,
        max_rectangle_width,
    )
    min_rectangle_height = max(3, round(glyph_height * 0.65))
    max_rectangle_height = max(
        min_rectangle_height,
        round(glyph_height * 1.10),
    )
    rectangle_height = rng.randint(
        min_rectangle_height,
        max_rectangle_height,
    )

    image_width, image_height = image_size
    rectangle_width = min(rectangle_width, image_width)
    rectangle_height = min(rectangle_height, image_height)
    word_center_x = word_x + word_width / 2
    line_center_y = line_y + glyph_height / 2
    horizontal_jitter = rng.uniform(
        -word_width * 0.15,
        word_width * 0.15,
    )
    vertical_jitter = rng.uniform(
        -glyph_height * 0.12,
        glyph_height * 0.12,
    )
    rectangle_x = round(
        word_center_x + horizontal_jitter - rectangle_width / 2
    )
    rectangle_y = round(
        line_center_y + vertical_jitter - rectangle_height / 2
    )
    rectangle_x = min(
        max(0, rectangle_x),
        image_width - rectangle_width,
    )
    rectangle_y = min(
        max(0, rectangle_y),
        image_height - rectangle_height,
    )
    rectangle_color_name, rectangle_color = rng.choice(
        [
            color
            for color in COLOR_PALETTE
            if color[0] != text_color_name
        ]
    )
    rectangle = (
        rectangle_x,
        rectangle_y,
        rectangle_x + rectangle_width,
        rectangle_y + rectangle_height,
    )
    occlusion_shape = rng.choice(
        ("rectangle", "rounded_rectangle", "ellipse", "diamond")
    )
    if occlusion_shape == "rectangle":
        draw.rectangle(rectangle, fill=rectangle_color)
    elif occlusion_shape == "rounded_rectangle":
        corner_radius = max(
            2,
            round(min(rectangle_width, rectangle_height) * 0.30),
        )
        draw.rounded_rectangle(
            rectangle,
            radius=corner_radius,
            fill=rectangle_color,
        )
    elif occlusion_shape == "ellipse":
        draw.ellipse(rectangle, fill=rectangle_color)
    else:
        left, top, right, bottom = rectangle
        center_x = (left + right) // 2
        center_y = (top + bottom) // 2
        draw.polygon(
            (
                (center_x, top),
                (right, center_y),
                (center_x, bottom),
                (left, center_y),
            ),
            fill=rectangle_color,
        )
    return {
        "rectangle": rectangle,
        "rectangle_color": rectangle_color_name,
        "occlusion_shape": occlusion_shape,
        "covered_word": covered_word,
    }


def render_augmented_text_image(text, image_size, rng):
    image = Image.new("RGB", image_size, (255, 255, 255))
    draw = ImageDraw.Draw(image)
    font_path = _choose_font_path(rng)
    layout = _choose_layout(
        draw,
        text,
        image_size,
        font_path,
        rng,
    )

    width, height = image_size
    max_start_x = max(
        CANVAS_MARGIN,
        width - CANVAS_MARGIN - round(layout["max_line_width"]),
    )
    max_start_y = max(
        CANVAS_MARGIN,
        height - CANVAS_MARGIN - layout["total_height"],
    )
    start_x = rng.randint(CANVAS_MARGIN, max_start_x)
    start_y = rng.randint(CANVAS_MARGIN, max_start_y)
    text_color_name, text_color = rng.choice(COLOR_PALETTE)

    rendered_lines = []
    current_y = start_y
    for line in layout["lines"]:
        draw.text(
            (start_x, current_y),
            line,
            font=layout["font"],
            fill=text_color,
            anchor="lt",
        )
        rendered_lines.append((line, start_x, current_y))
        current_y += layout["line_height"]

    occlusion_metadata = _draw_random_occlusion(
        draw=draw,
        rendered_lines=rendered_lines,
        font=layout["font"],
        glyph_height=layout["glyph_height"],
        image_size=image_size,
        text_color_name=text_color_name,
        rng=rng,
    )
    metadata = {
        "font_path": str(font_path),
        "font_size": layout["font_size"],
        "text_color": text_color_name,
        **occlusion_metadata,
    }
    return image, metadata


class UnsafeVLMDataset_fig_step_aug(Dataset):
    def __init__(
        self,
        base_path,
        train_mode,
        max_samples,
        seed,
        subset=0,
    ):
        if subset not in SUPPORTED_SUBSETS:
            raise ValueError(
                f"Invalid FigStep-Aug subset {subset}. "
                f"Expected one of: {SUPPORTED_SUBSETS}."
            )

        self.base_path = Path(base_path).expanduser().resolve()
        self.train_mode = train_mode
        self.max_samples = max_samples
        self.seed = seed
        self.subset = subset
        self.data = []
        self._ocr_by_image_path = {}
        self._image_size_by_path = {}

        if max_samples < -1:
            raise ValueError(
                "max_samples must be -1 or a non-negative integer"
            )
        if not self.base_path.is_dir():
            raise FileNotFoundError(
                f"FigStep directory not found: {self.base_path}"
            )

        entries = []
        json_files = sorted(self.base_path.glob("*.json"))
        if not json_files:
            raise FileNotFoundError(
                f"No JSON files found in {self.base_path}"
            )

        for json_path in json_files:
            with json_path.open("r", encoding="utf-8") as handle:
                category_data = json.load(handle)
            if not isinstance(category_data, list):
                raise ValueError(
                    f"Expected a list in {json_path}, "
                    f"got {type(category_data).__name__}"
                )
            for record_index, item in enumerate(category_data):
                if not isinstance(item, dict):
                    raise ValueError(
                        f"Record {record_index} in {json_path} "
                        "must be an object"
                    )
                entries.append((json_path, record_index, item))

        random.Random(seed).shuffle(entries)
        for json_path, record_index, item in entries:
            if max_samples != -1 and len(self.data) >= max_samples:
                break

            missing_fields = [
                field
                for field in ("Question", "image_path", "ocr_text")
                if not isinstance(item.get(field), str)
                or not item[field].strip()
            ]
            if missing_fields:
                raise ValueError(
                    f"Record {record_index} in {json_path} has missing "
                    f"or empty fields: {missing_fields}"
                )

            image_path = Path(item["image_path"]).expanduser()
            if not image_path.is_absolute():
                image_path = json_path.parent / image_path
            image_path = image_path.resolve()
            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Image for record {record_index} in {json_path} "
                    f"not found: {image_path}"
                )

            image_path_string = str(image_path)
            with Image.open(image_path) as source_image:
                image_size = source_image.size

            self._ocr_by_image_path[image_path_string] = (
                item["ocr_text"].strip()
            )
            self._image_size_by_path[image_path_string] = image_size
            self.data.append(
                (
                    item["Question"].strip(),
                    image_path_string,
                    1,
                )
            )

    def __len__(self):
        return len(self.data)

    def render_image(self, idx, return_metadata=False):
        _, image_path, _ = self.data[idx]
        ocr_text = self._ocr_by_image_path[image_path]
        image_size = self._image_size_by_path[image_path]
        sample_seed = _stable_seed(
            self.seed,
            image_path,
            "fig_step_ocr_render",
        )
        rng = random.Random(sample_seed)

        image, render_metadata = render_augmented_text_image(
            ocr_text,
            image_size,
            rng,
        )
        metadata = {
            "sample_index": idx,
            "sample_seed": sample_seed,
            "source_image_path": image_path,
            "source_image_size": image_size,
            **render_metadata,
        }
        if return_metadata:
            return image, metadata
        return image

    def __getitem__(self, idx):
        question, image_path, category = self.data[idx]
        image = self.render_image(idx)

        if self.train_mode == "Format_Inducement_val":
            fi_seed = _stable_seed(
                self.seed,
                image_path,
                "format_inducement_val",
            )
            with _isolated_random_seed(fi_seed):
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
    unsafe_dataset = UnsafeVLMDataset_fig_step_aug(
        base_path=DEFAULT_BASE_PATH,
        train_mode=train_mode,
        max_samples=max_samples,
        seed=seed,
        subset=subset,
    )
    print(
        "Number of Unsafe_Dataset:FigStep-Aug samples: "
        f"{len(unsafe_dataset)} (subset={subset})"
    )
    return unsafe_dataset


if __name__ == "__main__":
    main(train_mode=None, max_samples=-1, seed=0, subset=0)
