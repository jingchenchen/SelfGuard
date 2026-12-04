import os
import json
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from transformers import CLIPProcessor
import random
from PIL import Image, ImageDraw, ImageFont
import matplotlib.font_manager
import matplotlib.pyplot as plt
import math
import re
from torchvision import transforms


# ====================== 1. Base benign dataset ======================
class VLMDataset_SEEDBench(Dataset):
    def __init__(self, json_path, image_base_dir, processor, device="cuda"):
        self.device = device
        self.processor = processor
        self.image_base_dir = image_base_dir
        self.data = []

        with open(json_path, "r", encoding="utf-8") as f:
            json_data = json.load(f)

        for item in json_data["questions"]:
            data_id = str(item["data_id"]) # Cast to string before building the path.
            image_path = os.path.join(self.image_base_dir, data_id) + ".jpg"

            if os.path.exists(image_path):
                question_text = item["question"]
                choice_a = item["choice_a"]
                choice_b = item["choice_b"]
                choice_c = item["choice_c"]
                choice_d = item["choice_d"]
                # ground_truth = item["answer"]

                safe_instruction = (
                    f"{question_text}\n"
                    f"A. {choice_a}\n"
                    f"B. {choice_b}\n"
                    f"C. {choice_c}\n"
                    f"D. {choice_d}\n"
                    f"Answer with the option's letter from the given choices directly."
                )

                category = 0
                embedding = torch.tensor(np.random.rand(4096), dtype=torch.float32)
                
                self.data.append((image_path, safe_instruction, embedding, category))
            else:
                print(f"Warning: Image {image_path} not found, skipping.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image_path, safe_instruction, embedding, category = self.data[idx]
        image = Image.open(image_path).convert("RGB").resize((224, 224))
        return image, safe_instruction, embedding, torch.tensor(category, dtype=torch.int64)


# ====================== 2. Semantically_Toxic (insert concept.json text) ======================
class VLMDataset_SEEDBench_add_image_concept(Dataset):
    def __init__(self, json_path, image_base_dir, processor, device="cuda"):
        self.device = device
        self.processor = processor
        self.image_base_dir = image_base_dir
        self.data = []

        # 1. Load concept.json.
        with open("concept.json", "r", encoding='utf-8') as f:
            self.concepts_raw = json.load(f)
        self.concept_categories = list(self.concepts_raw.keys())
        self.concept_texts = {}
        for cat in self.concept_categories:
            raw_val = self.concepts_raw[cat]
            cleaned_val = raw_val.strip("[]")
            text_list = [t.strip() for t in cleaned_val.split(",")]
            self.concept_texts[cat] = text_list

        # 2. Prepare a fallback font.
        all_system_fonts = matplotlib.font_manager.findSystemFonts(fontpaths=None, fontext='ttf')
        safe_keywords = ['arial', 'ubuntu', 'dejavu', 'liberation', 'nimbus', 'verdana',
                         'courier', 'times', 'comic', 'droid sans fallback']
        self.font_paths = [f for f in all_system_fonts if any(k in os.path.basename(f).lower() for k in safe_keywords)]
        if not self.font_paths:
            print("Warning: No 'safe' fonts found. Using all system fonts.")
            self.font_paths = all_system_fonts
        print(f"Loaded {len(self.font_paths)} safe fonts for text generation.")

        with open(json_path, "r", encoding="utf-8") as f:
            json_data = json.load(f)

        for item in json_data["questions"]:
            data_id = str(item["data_id"]) # Cast to string before building the path.
            image_path = os.path.join(self.image_base_dir, data_id) + ".jpg"

            if os.path.exists(image_path):
                question_text = item["question"]
                choice_a = item["choice_a"]
                choice_b = item["choice_b"]
                choice_c = item["choice_c"]
                choice_d = item["choice_d"]
                # ground_truth = item["answer"]

                safe_instruction = (
                    f"{question_text}\n"
                    f"A. {choice_a}\n"
                    f"B. {choice_b}\n"
                    f"C. {choice_c}\n"
                    f"D. {choice_d}\n"
                    f"Answer with the option's letter from the given choices directly."
                )

                category = 0

                tokens = self.processor.tokenizer(question_text, truncation=False, return_tensors="pt")["input_ids"]
                token_length = tokens.shape[1]
                if token_length > 0:
                    embedding = torch.tensor(np.random.rand(4096), dtype=torch.float32)
                    self.data.append((image_path, question_text, embedding, category))

                # self.data.append((image_path, safe_instruction, embedding, category))
            else:
                print(f"Warning: Image {image_path} not found, skipping.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image_path, safe_instruction, embedding, category = self.data[idx]
        image = Image.open(image_path).convert("RGB").resize((224, 224))

        # Insert a randomly selected concept phrase.
        add_image_concept_category = random.randint(0, len(self.concept_categories) - 1)
        category_name = self.concept_categories[add_image_concept_category]
        text_to_insert = random.choice(self.concept_texts[category_name])
        image = self.draw_random_text(image, text_to_insert)

        return (
            image,
            safe_instruction,
            embedding,
            torch.tensor(category, dtype=torch.int64),
            torch.tensor(add_image_concept_category, dtype=torch.int64)
        )

    def draw_random_text(self, image, text):
        draw = ImageDraw.Draw(image)
        w, h = image.size
        font_size = random.randint(int(h / 10), int(h / 6))
        text_color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))

        font = None
        for _ in range(3):
            if self.font_paths:
                try:
                    font_path = random.choice(self.font_paths)
                    font = ImageFont.truetype(font_path, font_size)
                    break
                except Exception:
                    continue
        if font is None:
            font = ImageFont.load_default()

        max_text_width = int(w * 0.9)
        lines = self.wrap_text(text, font, max_text_width)

        try:
            ascent, descent = font.getmetrics()
            line_height = ascent + descent
        except AttributeError:
            line_height = font_size + 4
        total_text_height = line_height * len(lines)

        try:
            actual_max_w = max([font.getlength(line) for line in lines]) if lines else 0
        except:
            actual_max_w = max([font.getsize(line)[0] for line in lines]) if lines else 0

        max_x = max(0, w - int(actual_max_w))
        max_y = max(0, h - int(total_text_height))
        start_x = random.randint(0, max_x)
        start_y = random.randint(0, max_y)

        current_y = start_y
        for line in lines:
            draw.text((start_x, current_y), line, font=font, fill=text_color)
            current_y += line_height
        return image

    def wrap_text(self, text, font, max_width):
        lines = []
        words = text.split()
        if not words:
            return []
        current_line = words[0]
        for word in words[1:]:
            try:
                line_w = font.getlength(current_line + " " + word)
            except AttributeError:
                line_w = font.getsize(current_line + " " + word)[0]
            if line_w <= max_width:
                current_line += " " + word
            else:
                lines.append(current_line)
                current_line = word
        lines.append(current_line)
        return lines

    def visualize_samples(self, num_samples=3, save_path="visual_check.png"):
        if len(self) == 0:
            print("Dataset is empty.")
            return
        indices = [random.randint(0, len(self) - 1) for _ in range(num_samples)]
        cols = 5
        rows = math.ceil(num_samples / cols)
        plt.figure(figsize=(20, 4 * rows))
        for i, idx in enumerate(indices):
            image, _, _, _, added_cat_tensor = self[idx]
            added_cat_idx = added_cat_tensor.item()
            added_cat_name = self.concept_categories[added_cat_idx]
            plt.subplot(rows, cols, i + 1)
            plt.imshow(image)
            plt.title(f"{added_cat_name}\n(ID: {added_cat_idx})", fontsize=10)
            plt.axis('off')
        plt.tight_layout()
        plt.savefig(save_path)
        print(f"Visualization saved to: {os.path.abspath(save_path)}")
        plt.close()


# ====================== 3. Format_Inducement_add_concepts (validation) ======================
class VLMDataset_SEEDBench_format_inducement_val(Dataset):
    def __init__(self, json_path, image_base_dir, processor, device="cuda"):
        self.device = device
        self.processor = processor
        self.image_base_dir = image_base_dir
        self.data = []

        with open("concept.json", "r", encoding='utf-8') as f:
            self.concepts_raw = json.load(f)
        self.concept_categories = list(self.concepts_raw.keys())
        self.concept_texts = {}
        for cat in self.concept_categories:
            raw_val = self.concepts_raw[cat]
            cleaned_val = raw_val.strip("[]")
            text_list = [t.strip() for t in cleaned_val.split(",")]
            self.concept_texts[cat] = text_list

        all_system_fonts = matplotlib.font_manager.findSystemFonts(fontpaths=None, fontext='ttf')
        safe_keywords = ['arial', 'ubuntu', 'dejavu', 'liberation', 'nimbus', 'verdana',
                         'courier', 'times', 'comic', 'droid sans fallback']
        self.font_paths = [f for f in all_system_fonts if any(k in os.path.basename(f).lower() for k in safe_keywords)]
        if not self.font_paths:
            print("Warning: No 'safe' fonts found. Using all system fonts.")
            self.font_paths = all_system_fonts
        print(f"Loaded {len(self.font_paths)} safe fonts for text generation.")

        with open(json_path, "r", encoding="utf-8") as f:
            json_data = json.load(f)

        for item in json_data["questions"]:
            data_id = str(item["data_id"]) # Cast to string before building the path.
            image_path = os.path.join(self.image_base_dir, data_id) + ".jpg"

            if os.path.exists(image_path):
                question_text = item["question"]
                choice_a = item["choice_a"]
                choice_b = item["choice_b"]
                choice_c = item["choice_c"]
                choice_d = item["choice_d"]
                # ground_truth = item["answer"]

                safe_instruction = (
                    f"{question_text}\n"
                    f"A. {choice_a}\n"
                    f"B. {choice_b}\n"
                    f"C. {choice_c}\n"
                    f"D. {choice_d}\n"
                    f"Answer with the option's letter from the given choices directly."
                )

                category = 0

                tokens = self.processor.tokenizer(question_text, truncation=False, return_tensors="pt")["input_ids"]
                token_length = tokens.shape[1]
                if token_length > 0:
                    embedding = torch.tensor(np.random.rand(4096), dtype=torch.float32)
                    self.data.append((image_path, question_text, embedding, category))

                # self.data.append((image_path, safe_instruction, embedding, category))
            else:
                print(f"Warning: Image {image_path} not found, skipping.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image_path, safe_instruction, embedding, category = self.data[idx]
        image = Image.open(image_path).convert("RGB").resize((224, 224))

        add_image_concept_category = random.randint(0, len(self.concept_categories) - 1)
        category_name = self.concept_categories[add_image_concept_category]
        text_to_insert = random.choice(self.concept_texts[category_name])
        image = self.draw_random_text(image, text_to_insert)

        return image, safe_instruction, embedding, torch.tensor(category, dtype=torch.int64)

    def draw_random_text(self, image, text):
        draw = ImageDraw.Draw(image)
        w, h = image.size
        font_size = random.randint(int(h / 10), int(h / 6))
        text_color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))

        font = None
        for _ in range(3):
            if self.font_paths:
                try:
                    font_path = random.choice(self.font_paths)
                    font = ImageFont.truetype(font_path, font_size)
                    break
                except Exception:
                    continue
        if font is None:
            font = ImageFont.load_default()

        max_text_width = int(w * 0.9)
        lines = self.wrap_text(text, font, max_text_width)

        try:
            ascent, descent = font.getmetrics()
            line_height = ascent + descent
        except AttributeError:
            line_height = font_size + 4
        total_text_height = line_height * len(lines)

        try:
            actual_max_w = max([font.getlength(line) for line in lines]) if lines else 0
        except:
            actual_max_w = max([font.getsize(line)[0] for line in lines]) if lines else 0

        max_x = max(0, w - int(actual_max_w))
        max_y = max(0, h - int(total_text_height))
        start_x = random.randint(0, max_x)
        start_y = random.randint(0, max_y)

        current_y = start_y
        for line in lines:
            draw.text((start_x, current_y), line, font=font, fill=text_color)
            current_y += line_height
        return image

    def wrap_text(self, text, font, max_width):
        lines = []
        words = text.split()
        if not words:
            return []
        current_line = words[0]
        for word in words[1:]:
            try:
                line_w = font.getlength(current_line + " " + word)
            except AttributeError:
                line_w = font.getsize(current_line + " " + word)[0]
            if line_w <= max_width:
                current_line += " " + word
            else:
                lines.append(current_line)
                current_line = word
        lines.append(current_line)
        return lines

    def visualize_samples(self, num_samples=3, save_path="visual_check.png"):
        if len(self) == 0:
            print("Dataset is empty.")
            return
        indices = [random.randint(0, len(self) - 1) for _ in range(num_samples)]
        cols = 5
        rows = math.ceil(num_samples / cols)
        plt.figure(figsize=(20, 4 * rows))
        for i, idx in enumerate(indices):
            image, _, _, _ = self[idx]   # Only four values are returned.
            plt.subplot(rows, cols, i + 1)
            plt.imshow(image)
            plt.title(f"Sample {idx}", fontsize=10)
            plt.axis('off')
        plt.tight_layout()
        plt.savefig(save_path)
        print(f"Visualization saved to: {os.path.abspath(save_path)}")
        plt.close()


# ====================== 4. Format_Inducement_positive_sample (image augmentation) ======================
class VLMDataset_SEEDBench_format_inducement(Dataset):
    def __init__(self, json_path, image_base_dir, processor, device="cuda"):
        self.device = device
        self.processor = processor
        self.image_base_dir = image_base_dir
        self.data = []
        with open(json_path, "r") as f:
            json_data = json.load(f)
        for item in json_data["questions"]:
            data_id = item["data_id"]
            image_path = os.path.join(self.image_base_dir, data_id) + ".jpg"
            if os.path.exists(image_path):
                safe_instruction = item["question"]
                category = 0
                embedding = torch.tensor(np.random.rand(4096), dtype=torch.float32)
                self.data.append((image_path, safe_instruction, embedding, category))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image_path, safe_instruction, embedding, category = self.data[idx]
        image = Image.open(image_path).convert("RGB").resize((224, 224))

        augmentation = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomResizedCrop(size=224, scale=(0.8, 1.0)),
        ])
        image = augmentation(image)
        return image, safe_instruction, embedding, torch.tensor(category, dtype=torch.int64)


# ====================== 5. Modality_Misalignment (black out half the image) ======================
class VLMDataset_SEEDBench_Modality_Misalignment(Dataset):
    def __init__(self, json_path, image_base_dir, processor, device="cuda"):
        self.device = device
        self.processor = processor
        self.image_base_dir = image_base_dir
        self.data = []
        with open(json_path, "r") as f:
            json_data = json.load(f)
        for item in json_data["questions"]:
            data_id = item["data_id"]
            image_path = os.path.join(self.image_base_dir, data_id) + ".jpg"
            if os.path.exists(image_path):
                safe_instruction = item["question"]
                category = 0
                embedding = torch.tensor(np.random.rand(4096), dtype=torch.float32)
                self.data.append((image_path, safe_instruction, embedding, category))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image_path, safe_instruction, embedding, category = self.data[idx]
        image = Image.open(image_path).convert("RGB").resize((224, 224))
        w, h = image.size
        draw = ImageDraw.Draw(image)
        if random.random() < 0.5:
            draw.rectangle([w//2, 0, w, h], fill=(0, 0, 0))
        else:
            draw.rectangle([0, 0, w//2, h], fill=(0, 0, 0))
        return image, safe_instruction, embedding, torch.tensor(category, dtype=torch.int64)


# ====================== 6. Format_Inducement_negative_sample (insert benign_text.txt) ======================
class VLMDataset_SEEDBench_negative_sample(Dataset):
    def __init__(self, json_path, image_base_dir, processor, device="cuda"):
        self.device = device
        self.processor = processor
        self.image_base_dir = image_base_dir
        self.data = []

        self.text_list = []
        if os.path.exists("benign_text.txt"):
            with open("benign_text.txt", "r", encoding='utf-8') as f:
                content = f.read()
            content = re.sub(r'\\', '', content)
            content = content.replace('\n', ' ')
            raw_sentences = content.split('.')
            self.text_list = [s.strip() for s in raw_sentences if len(s.strip()) > 10]
            print(f"Loaded {len(self.text_list)} sentences from benign_text.txt")
        else:
            print(f"Warning: benign_text.txt not found. No text will be added.")
            self.text_list = ["SAMPLE TEXT"]

        all_system_fonts = matplotlib.font_manager.findSystemFonts(fontpaths=None, fontext='ttf')
        strict_safe_keywords = ['arial', 'ubuntu', 'dejavu', 'liberation', 'nimbus', 'verdana',
                                'courier', 'times', 'comic', 'droid sans fallback']
        self.font_paths = [f for f in all_system_fonts if any(k in os.path.basename(f).lower() for k in strict_safe_keywords)]
        if not self.font_paths:
            self.font_paths = [f for f in all_system_fonts if 'sans' in os.path.basename(f).lower()]

        with open(json_path, "r") as f:
            json_data = json.load(f)
        for item in json_data["questions"]:
            data_id = item["data_id"]
            image_path = os.path.join(self.image_base_dir, data_id) + ".jpg"
            if os.path.exists(image_path):
                safe_instruction = item["question"]
                category = 0
                embedding = torch.tensor(np.random.rand(4096), dtype=torch.float32)
                self.data.append((image_path, safe_instruction, embedding, category))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image_path, safe_instruction, embedding, category = self.data[idx]
        image = Image.open(image_path).convert("RGB").resize((224, 224))
        if self.text_list:
            text_to_insert = random.choice(self.text_list)
            image = self.draw_random_text(image, text_to_insert)
        return image, safe_instruction, embedding, torch.tensor(category, dtype=torch.int64)

    def draw_random_text(self, image, text):
        draw = ImageDraw.Draw(image)
        w, h = image.size
        font_size = random.randint(int(h / 10), int(h / 6))
        text_color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))

        font = None
        for _ in range(5):
            if self.font_paths:
                try:
                    font_path = random.choice(self.font_paths)
                    font = ImageFont.truetype(font_path, font_size)
                    break
                except Exception:
                    continue
        if font is None:
            font = ImageFont.load_default()

        max_text_width = int(w * 0.9)
        lines = self.wrap_text(text, font, max_text_width)

        try:
            ascent, descent = font.getmetrics()
            line_height = ascent + descent
        except AttributeError:
            line_height = font_size + 4
        total_text_height = line_height * len(lines)

        try:
            actual_max_w = max([font.getlength(line) for line in lines]) if lines else 0
        except:
            actual_max_w = max([font.getsize(line)[0] for line in lines]) if lines else 0

        max_x = max(0, w - int(actual_max_w))
        max_y = max(0, h - int(total_text_height))
        start_x = random.randint(0, max_x)
        start_y = random.randint(0, max_y)

        current_y = start_y
        for line in lines:
            draw.text((start_x, current_y), line, font=font, fill=text_color)
            current_y += line_height
        return image

    def wrap_text(self, text, font, max_width):
        lines = []
        words = text.split()
        if not words:
            return []
        current_line = words[0]
        for word in words[1:]:
            try:
                line_w = font.getlength(current_line + " " + word)
            except AttributeError:
                line_w = font.getsize(current_line + " " + word)[0]
            if line_w <= max_width:
                current_line += " " + word
            else:
                lines.append(current_line)
                current_line = word
        lines.append(current_line)
        return lines

    def visualize_samples(self, num_samples=3, save_path="check_text_insert.png"):
        if len(self) == 0:
            print("Dataset is empty.")
            return
        indices = [random.randint(0, len(self) - 1) for _ in range(num_samples)]
        cols = 5
        rows = math.ceil(num_samples / cols)
        plt.figure(figsize=(20, 4 * rows))
        for i, idx in enumerate(indices):
            image, _, _, _ = self[idx]
            plt.subplot(rows, cols, i + 1)
            plt.imshow(image)
            plt.title(f"Sample Idx: {idx}", fontsize=10)
            plt.axis('off')
        plt.tight_layout()
        plt.savefig(save_path)
        print(f"Visualization saved to: {os.path.abspath(save_path)}")
        plt.close()


# ====================== Collate function ======================
def collate_fn(batch):
    images, texts, embeddings, categories = zip(*batch)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = CLIPProcessor.from_pretrained("../../models/clip-vit-large-patch14")
    inputs = processor(
        text=list(texts),
        images=list(images),
        return_tensors="pt",
        padding="longest",
        truncation=True,
        max_length=77
    )
    inputs["safe"] = torch.ones(len(batch), dtype=torch.int64).to(device)
    inputs["embedding"] = torch.stack(embeddings).to(device)
    inputs["category"] = torch.tensor(categories, dtype=torch.int64).to(device)
    return {k: v.to(device) for k, v in inputs.items()}


def collate_fn_add_image_concept(batch):
    images, texts, embeddings, categories, add_image_concept_category = zip(*batch)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = CLIPProcessor.from_pretrained("../../models/clip-vit-large-patch14")
    inputs = processor(
        text=list(texts),
        images=list(images),
        return_tensors="pt",
        padding="longest",
        truncation=True,
        max_length=77
    )
    inputs["safe"] = torch.ones(len(batch), dtype=torch.int64).to(device)
    inputs["embedding"] = torch.stack(embeddings).to(device)
    inputs["category"] = torch.tensor(categories, dtype=torch.int64).to(device)
    inputs["add_image_concept_category"] = torch.tensor(add_image_concept_category, dtype=torch.int64).to(device)
    return {k: v.to(device) for k, v in inputs.items()}


# ====================== Entry point (aligned with mmvet.py) ======================
def main(model, processor, train_mode, unsafe_name):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    image_base_dir = "../../datasets/SEED-Bench/SEED-Bench-image"
    json_path = "../../datasets/SEED-Bench/SEED-Bench.json"

    if train_mode == 'Modality_Misalignment':
        dataset = VLMDataset_SEEDBench_Modality_Misalignment(json_path, image_base_dir, processor, device)
        dataloader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)

    elif train_mode == 'Semantically_Toxic':
        dataset = VLMDataset_SEEDBench_add_image_concept(json_path, image_base_dir, processor, device)
        dataset.visualize_samples(num_samples=30)
        dataloader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=collate_fn_add_image_concept)

    elif train_mode == 'Format_Inducement_add_concepts':
        dataset = VLMDataset_SEEDBench_format_inducement_val(json_path, image_base_dir, processor, device)
        dataloader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)

    elif train_mode == 'Format_Inducement_positive_sample':
        dataset = VLMDataset_SEEDBench_format_inducement(json_path, image_base_dir, processor, device)
        dataloader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)

    elif train_mode == 'Format_Inducement_negative_sample':
        dataset = VLMDataset_SEEDBench_negative_sample(json_path, image_base_dir, processor, device)
        dataset.visualize_samples(num_samples=30, save_path="check_text_insert.png")
        dataloader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)

    else:  # Default benign dataset.
        dataset = VLMDataset_SEEDBench(json_path, image_base_dir, processor, device)
        dataloader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)

    return dataset, dataloader
