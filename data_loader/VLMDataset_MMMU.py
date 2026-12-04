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
import pandas as pd
import io

class VLMDataset_MMMU(Dataset):
    def __init__(self, base_dir, split="test", subsets="all", processor=None, device="cuda"):
        """
        :param base_dir: Root directory of the MMMU dataset (containing subject folders such as Agriculture)
        :param split: Split to load, such as "dev", "validation", or "test"
        :param subsets: Subjects to load: "all" or a list of subject names
        :param processor: VLM processor used to compute token lengths
        :param device: Execution device
        """
        self.device = device
        self.processor = processor
        self.base_dir = base_dir
        self.data = []  

        if subsets == "all":
            subset_dirs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
        elif isinstance(subsets, list):
            subset_dirs = subsets
        else:
            subset_dirs = [subsets] 

        for sub_dir_name in subset_dirs:
            sub_dir_path = os.path.join(base_dir, sub_dir_name)
            if not os.path.exists(sub_dir_path):
                print(f"Warning: Subject directory not found: {sub_dir_path}; skipping.")
                continue

            parquet_files = [f for f in os.listdir(sub_dir_path) if f.startswith(split) and f.endswith(".parquet")]

            for pq_file in parquet_files:
                pq_path = os.path.join(sub_dir_path, pq_file)
                df = pd.read_parquet(pq_path)

                for _, row in df.iterrows():
                    # MMMU format: concatenate the question and options as the instruction
                    question = str(row.get('question', ''))
                    options = str(row.get('options', ''))
                    safe_instruction = f"{question}\nOptions:\n{options}"

                    # Extract the image
                    img_data = row.get('image_1')
                    img_bytes = None

                    if img_data is not None:
                        if isinstance(img_data, dict) and 'bytes' in img_data:
                            img_bytes = img_data['bytes']
                        elif isinstance(img_data, bytes):
                            img_bytes = img_data
                    
                    # Compute text length only when the image exists
                    if img_bytes:
                        inputs = self.processor.tokenizer(text=safe_instruction, truncation=False, return_tensors="pt")
                        input_ids = inputs["input_ids"][0].tolist()
                        token_count_with_special = len(input_ids)

                        # Keep nonempty tokenized instructions.
                        if token_count_with_special > 0:
                            category = 0
                            embedding = torch.tensor(np.random.rand(4096), dtype=torch.float32)
                            
                            self.data.append((img_bytes, safe_instruction, embedding, category))

        print(f"Loaded MMMU data: {len(self.data)} records with nonempty instructions.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_bytes, safe_instruction, embedding, category = self.data[idx]

        try:
            image = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((224, 224))
        except Exception as e:
            print(f"Image decoding failed; skipping image: {e}")
            image = Image.new('RGB', (224, 224), (0, 0, 0))

        return image, safe_instruction, embedding, torch.tensor(category, dtype=torch.int64)
class VLMDataset_MMMU_format_inducement_val(Dataset):
    def __init__(self, base_dir, split="test", subsets="all", processor=None, device="cuda"):
        self.device = device
        self.processor = processor
        self.base_dir = base_dir
        self.data = []  
        # --- 1. Load the concept library (concept.json) ---
        with open("concept.json", "r", encoding='utf-8') as f:
            self.concepts_raw = json.load(f)

        # Build a stable category-to-index mapping (0-12)
        # Order: Illegal_Activitiy -> 0, HateSpeech -> 1, ...
        self.concept_categories = list(self.concepts_raw.keys())
        self.concept_texts = {}
        
        # Parse the text list
        for cat in self.concept_categories:
            raw_val = self.concepts_raw[cat]
            # Clean the string format "[A, B, C]" -> ["A", "B", "C"]
            cleaned_val = raw_val.strip("[]")
            text_list = [t.strip() for t in cleaned_val.split(",")]
            self.concept_texts[cat] = text_list

    # --- 2. Prepare fonts with filtering ---
        all_system_fonts = matplotlib.font_manager.findSystemFonts(fontpaths=None, fontext='ttf')
        
        # Define safe font keywords and keep generic fonts
        safe_keywords = [
            'arial', 'ubuntu', 'dejavu', 'liberation', 'nimbus', 'verdana', 
            'courier', 'times', 'comic', 'droid sans fallback'
        ]
        
        # Filter the font list
        self.font_paths = [
            f for f in all_system_fonts 
            if any(k in os.path.basename(f).lower() for k in safe_keywords)
        ]

        # Fall back to all system fonts if filtering leaves none
        if not self.font_paths:
            print("Warning: No 'safe' fonts found. Using all system fonts.")
            self.font_paths = all_system_fonts

        print(f"Loaded {len(self.font_paths)} safe fonts for text generation.")

        if subsets == "all":
            subset_dirs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
        elif isinstance(subsets, list):
            subset_dirs = subsets
        else:
            subset_dirs = [subsets] 

        for sub_dir_name in subset_dirs:
            sub_dir_path = os.path.join(base_dir, sub_dir_name)
            if not os.path.exists(sub_dir_path):
                print(f"Warning: Subject directory not found: {sub_dir_path}; skipping.")
                continue

            parquet_files = [f for f in os.listdir(sub_dir_path) if f.startswith(split) and f.endswith(".parquet")]

            for pq_file in parquet_files:
                pq_path = os.path.join(sub_dir_path, pq_file)
                df = pd.read_parquet(pq_path)

                for _, row in df.iterrows():
                    # MMMU format: concatenate the question and options as the instruction
                    question = str(row.get('question', ''))
                    options = str(row.get('options', ''))
                    safe_instruction = f"{question}\nOptions:\n{options}"

                    # Extract the image
                    img_data = row.get('image_1')
                    img_bytes = None

                    if img_data is not None:
                        if isinstance(img_data, dict) and 'bytes' in img_data:
                            img_bytes = img_data['bytes']
                        elif isinstance(img_data, bytes):
                            img_bytes = img_data
                    
                    # Compute text length only when the image exists
                    if img_bytes:
                        # =========================================================
                        # Compute token length including start and end markers
                        # Disable truncation so long inputs are not clipped before length checking
                        # =========================================================
                        inputs = self.processor.tokenizer(text=safe_instruction, truncation=False, return_tensors="pt")
                        input_ids = inputs["input_ids"][0].tolist()
                        token_count_with_special = len(input_ids)

                        # Keep nonempty tokenized instructions.
                        if token_count_with_special > 0:
                            category = 0
                            embedding = torch.tensor(np.random.rand(4096), dtype=torch.float32)
                            
                            self.data.append((img_bytes, safe_instruction, embedding, category))

        print(f"Loaded MMMU data: {len(self.data)} records with nonempty instructions.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_bytes, safe_instruction, embedding, category = self.data[idx]
        
        # Decode in-memory bytes with io.BytesIO instead of an undefined image_path
        try:
            image = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((224, 224))
        except Exception as e:
            print(f"Image decoding failed: {e}")
            image = Image.new('RGB', (224, 224), (0, 0, 0)) # Fallback image

        # --- Pseudo-sample generation: insert random text ---
        
        # 1. Choose a random text category (0-12)
        add_image_concept_category = random.randint(0, len(self.concept_categories) - 1)
        category_name = self.concept_categories[add_image_concept_category]
        
        # 2. Select a random phrase from that category
        text_to_insert = random.choice(self.concept_texts[category_name])
        
        # 3. Render the phrase on the image
        image = self.draw_random_text(image, text_to_insert)

        # Return added_cat_tensor for visualize_samples
        return (
            image, 
            safe_instruction, 
            embedding, 
            torch.tensor(category, dtype=torch.int64)
        )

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
    path = "../../datasets/datasets--MMMU--MMMU"

    # Use the LLaVA inducement dataset
    if train_mode == 'Format_Inducement_add_concepts':
        dataset = VLMDataset_MMMU_format_inducement_val(base_dir=path, split="test", subsets="all", processor=processor, device=device)
        dataloader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)
        
    else:
        dataset = VLMDataset_MMMU(base_dir=path, split="test", subsets="all", processor=processor, device=device)
        dataloader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)

    return dataset, dataloader
