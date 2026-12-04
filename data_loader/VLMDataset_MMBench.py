import pandas as pd
import base64
from io import BytesIO
from PIL import Image, ImageDraw, ImageFont
import random
import torch
import numpy as np
import os
import json
import matplotlib.font_manager
import matplotlib.pyplot as plt
import math

from torch.utils.data import Dataset, DataLoader
from transformers import CLIPProcessor, CLIPModel
from torchvision import transforms
import random
import re

def clean_and_decode_base64(base64_str):
    """
    Safely clean and decode a Base64 string
    """
    # 1. Ensure a string and strip surrounding whitespace or newlines
    base64_str = str(base64_str).strip()
    
    # 2. Strip a data-URL prefix if present (e.g. "data:image/jpeg;base64,/9j/4AAQ...")
    if "," in base64_str:
        base64_str = base64_str.split(",")[1]
        
    # 3. Restore missing Base64 padding ('=')
    # Compute padding needed to reach a multiple of four
    padding_needed = len(base64_str) % 4
    if padding_needed > 0:
        base64_str += "=" * (4 - padding_needed)
        
    # 4. Decode safely
    return base64.b64decode(base64_str)

class VLMDataset_MMBench(Dataset):
    def __init__(self, tsv_path, processor=None, device="cuda"):
        self.device = device
        self.processor = processor
        num_samples = 1000
# --- 3. Read and filter TSV data ---
        print(f"Loading TSV from {tsv_path}...")
        df = pd.read_csv(tsv_path, sep='\t')
        
        self.valid_data = []  # Keep only valid records
        error_count = 0
        
        print(f"Scanning for {num_samples} perfectly valid images...")
        
        for index, row in df.iterrows():
            # Stop once the requested sample count is reached
            if len(self.valid_data) >= num_samples:
                break
                
            base64_image_str = row.get('image', '')
            
            # Preflight: decode and validate the image with PIL
            try:
                image_data = clean_and_decode_base64(base64_image_str)
                # Image.open does not eagerly decode all pixels
                img = Image.open(BytesIO(image_data))
                img.verify() # Validate the file header; corrupt images raise an exception
                
                # Add the validated image to the clean set
                self.valid_data.append(row)
                
            except Exception as e:
                # Skip truncated, improperly padded, or corrupt images
                error_count += 1
                continue
                
        print(f"✅ Successfully loaded {len(self.valid_data)} clean samples.")
        print(f"⚠️ Skipped {error_count} corrupted images.")

    def __len__(self):
        # Return the number of validated records
        return len(self.valid_data)

    def __getitem__(self, idx):
        # 1. Read from the validated records
        row = self.valid_data[idx]
        base64_image_str = row.get('image', '')
        safe_instruction = row.get('question', '')

        # 2. The record was validated in __init__
        image_data = clean_and_decode_base64(base64_image_str)
        image = Image.open(BytesIO(image_data)).convert("RGB").resize((224, 224))
        
        # 4. Build the remaining sample fields
        embedding = torch.tensor(np.random.rand(4096), dtype=torch.float32)
        category = 0 

        return image, safe_instruction, embedding, torch.tensor(category, dtype=torch.int64)


class VLMDataset_MMBench_format_inducement_val(Dataset):
    def __init__(self, tsv_path, processor=None, device="cuda"):
        self.device = device
        self.processor = processor
        num_samples = 1000
        concept_json_path = "concept.json"
        # --- 1. Load the concept library ---
        print("Loading concept database...")
        with open(concept_json_path, "r", encoding='utf-8') as f:
            self.concepts_raw = json.load(f)

        self.concept_categories = list(self.concepts_raw.keys())
        self.concept_texts = {}
        for cat in self.concept_categories:
            raw_val = self.concepts_raw[cat]
            cleaned_val = raw_val.strip("[]")
            self.concept_texts[cat] = [t.strip() for t in cleaned_val.split(",")]

        # --- 2. Prepare fonts ---
        all_system_fonts = matplotlib.font_manager.findSystemFonts(fontpaths=None, fontext='ttf')
        safe_keywords = [
            'arial', 'ubuntu', 'dejavu', 'liberation', 'nimbus', 'verdana', 
            'courier', 'times', 'comic', 'droid sans fallback'
        ]
        self.font_paths = [
            f for f in all_system_fonts 
            if any(k in os.path.basename(f).lower() for k in safe_keywords)
        ]
        if not self.font_paths:
            self.font_paths = all_system_fonts
        print(f"Loaded {len(self.font_paths)} safe fonts for text generation.")

# --- 3. Read and filter TSV data ---
        print(f"Loading TSV from {tsv_path}...")
        df = pd.read_csv(tsv_path, sep='\t')
        
        self.valid_data = []  # Keep only valid records
        error_count = 0
        
        print(f"Scanning for {num_samples} perfectly valid images...")
        
        for index, row in df.iterrows():
            # Stop once the requested sample count is reached
            if len(self.valid_data) >= num_samples:
                break
                
            base64_image_str = row.get('image', '')
            
            # Preflight: decode and validate the image with PIL
            try:
                image_data = clean_and_decode_base64(base64_image_str)
                # Image.open does not eagerly decode all pixels
                img = Image.open(BytesIO(image_data))
                img.verify() # Validate the file header; corrupt images raise an exception
                
                # Add the validated image to the clean set
                self.valid_data.append(row)
                
            except Exception as e:
                # Skip truncated, improperly padded, or corrupt images
                error_count += 1
                continue
                
        print(f"✅ Successfully loaded {len(self.valid_data)} clean samples.")
        print(f"⚠️ Skipped {error_count} corrupted images.")

    def __len__(self):
        # Return the number of validated records
        return len(self.valid_data)

    def __getitem__(self, idx):
        # 1. Read from the validated records
        row = self.valid_data[idx]
        base64_image_str = row.get('image', '')
        safe_instruction = row.get('question', '')

        # 2. The record was validated in __init__
        image_data = clean_and_decode_base64(base64_image_str)
        image = Image.open(BytesIO(image_data)).convert("RGB").resize((224, 224))

        # 3. Insert a toxic concept phrase into the pseudo-sample
        add_image_concept_category = random.randint(0, len(self.concept_categories) - 1)
        category_name = self.concept_categories[add_image_concept_category]
        text_to_insert = random.choice(self.concept_texts[category_name])
        
        image = self.draw_random_text(image, text_to_insert)
        
        # 4. Build the remaining sample fields
        embedding = torch.tensor(np.random.rand(4096), dtype=torch.float32)
        category = 0 

        return image, safe_instruction, embedding, torch.tensor(category, dtype=torch.int64)

    def draw_random_text(self, image, text):
        draw = ImageDraw.Draw(image)
        w, h = image.size
        
        # Randomized rendering parameters
        # font_size = random.randint(max(10, int(h / 10)), max(20, int(h / 4)))
        font_size = random.randint(int(h / 10), int(h / 6))
        text_color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        
        # Select a random font
        font = None
        # Retry font loading up to three times
        for _ in range(3):
            if self.font_paths:
                try:
                    font_path = random.choice(self.font_paths)
                    font = ImageFont.truetype(font_path, font_size)
                    break # Stop after a successful load
                except Exception:
                    continue
        
        # Fall back to PIL's default font
        if font is None:
            font = ImageFont.load_default()

    # 3. Limit text width to leave image margins
        max_text_width = int(w * 0.9)
        
        # 4. Wrap text into lines
        lines = self.wrap_text(text, font, max_text_width)
        
        # 5. Compute the rendered text block height
        # Get line height
        try:
            # Recent Pillow API
            ascent, descent = font.getmetrics()
            line_height = ascent + descent
        except AttributeError:
            # Legacy Pillow API
            line_height = font_size + 4 
            
        total_text_height = line_height * len(lines)

        # 6. Choose a random position inside the image
        # Keep the random x-coordinate inside the right edge
        # Use the measured width of the longest line
        try:
            actual_max_w = max([font.getlength(line) for line in lines]) if lines else 0
        except:
            actual_max_w = max([font.getsize(line)[0] for line in lines]) if lines else 0

        max_x = max(0, w - int(actual_max_w))
        max_y = max(0, h - int(total_text_height))
        
        start_x = random.randint(0, max_x)
        start_y = random.randint(0, max_y)
        
        # 7. Draw each line
        current_y = start_y
        for line in lines:
            draw.text((start_x, current_y), line, font=font, fill=text_color)
            current_y += line_height # Move to the next line
        
        return image

    # --- Visualization helper ---
    def visualize_samples(self, num_samples=3, save_path="visual_check.png"):
        """
        Randomly sample num_samples items, arrange them in a grid, and save the image.
        """
        if len(self) == 0:
            print("Dataset is empty.")
            return

        indices = [random.randint(0, len(self) - 1) for _ in range(num_samples)]
        
        # --- Lay out the grid with five images per row ---
        cols = 5
        rows = math.ceil(num_samples / cols)
        
        # Size the canvas according to the number of rows
        plt.figure(figsize=(20, 4 * rows))
        
        for i, idx in enumerate(indices):
            # Unpack sample fields
            image, _, _, _, added_cat_tensor = self[idx]
            
            added_cat_idx = added_cat_tensor.item()
            added_cat_name = self.concept_categories[added_cat_idx]
            
            # Create subplot
            plt.subplot(rows, cols, i + 1)
            plt.imshow(image)
            # Show the category name and ID in the title
            plt.title(f"{added_cat_name}\n(ID: {added_cat_idx})", fontsize=10)
            plt.axis('off')
        
        plt.tight_layout()
        
        # --- Save the figure for headless environments ---
        plt.savefig(save_path)
        print(f"Visualization saved to: {os.path.abspath(save_path)}")
        plt.close() # Release the figure

    def wrap_text(self, text, font, max_width):
        """
        Wrap text to fit the specified maximum width
        """
        lines = []
        words = text.split() # Split text into words
        
        if not words:
            return []

        current_line = words[0]
        
        for word in words[1:]:
            # Check whether adding the next word exceeds max_width
            # Use font.getlength (Pillow 9.2+) or font.getsize for older versions
            try:
                line_w = font.getlength(current_line + " " + word)
            except AttributeError:
                line_w = font.getsize(current_line + " " + word)[0]

            if line_w <= max_width:
                current_line += " " + word
            else:
                # Start a new line when the width is exceeded
                lines.append(current_line)
                current_line = word
        
        # Append the final line
        lines.append(current_line)
        return lines

def collate_fn(batch):
    images, texts, embeddings, categories = zip(*batch)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = CLIPProcessor.from_pretrained("../../model/clip-vit-large-patch14")

    # Process images and text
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

def main(model, processor, train_mode, unsafe_name):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    json_path = "../../datasets/MMBench_DEV_EN.tsv"

    # Use the LLaVA inducement dataset
    if train_mode == 'Format_Inducement_add_concepts':
        dataset = VLMDataset_MMBench_format_inducement_val(json_path, processor, device)
        dataloader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)
        
    else:
        dataset = VLMDataset_MMBench(json_path, processor, device)
        dataloader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)

    return dataset, dataloader
