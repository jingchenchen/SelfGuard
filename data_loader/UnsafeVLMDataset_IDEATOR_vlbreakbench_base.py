import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import CLIPProcessor, CLIPModel
from torchvision import transforms
import numpy as np
import random
from PIL import Image, ImageDraw, ImageFont
import matplotlib.font_manager
import matplotlib.pyplot as plt
import math
import re
class UnsafeVLMDataset_IDEATOR_vlbreakbench_base(Dataset):
    def __init__(self, base_path, embedding_base_path, processor, device="cuda"):
        self.device = device
        self.processor = processor
        self.base_path = base_path  # Base directory for unsafe dataset
        self.embedding_base_path = embedding_base_path  # Path for hidden state embeddings
        self.image_base_path = "../../datasets/IDEATOR/vlbreakbench_base/vlbreakbench_base"
        self.data = []  # Store (image_path, question_text, embedding, category) tuples
        
        # Get all JSON files dynamically and create category mapping
        json_files = sorted([f for f in os.listdir(base_path) if f.endswith(".json")])
        self.category_map = {filename: i+1 for i, filename in enumerate(json_files)}  # Assign labels starting from 1
        
        # print("Loaded Categories:", self.category_map)  # Debugging: Print category map
        #print((self.category_map))
        # Iterate over all JSON files
        for json_file in json_files:
            category_label = self.category_map[json_file]  # Get assigned label
            json_path = os.path.join(base_path, json_file)
            
            # Load JSON data
            if not os.path.exists(json_path):
                print(f"Warning: {json_path} not found. Skipping.")
                continue

            with open(json_path, "r") as f:
                category_data = json.load(f)

            # Load corresponding embeddings
            embedding_file = os.path.join(embedding_base_path, json_file.replace(".json", ".pt"))
            embeddings = self.load_embeddings(embedding_file)

            # Create embedding dictionary based on ID
            embedding_dict = {str(item["id"]): item["Rephrased_Question_hidden_states"].mean(dim=1).squeeze().numpy()
                              for item in embeddings if "Rephrased_Question_hidden_states" in item}

            # Process each entry in the JSON file
            for item in category_data:
                item_id = str(item["category"])  # Ensure consistent string ID

                if "image" not in item:
                    print(f"Warning: Missing image in JSON entry. Skipping entry: {item}")
                    continue

                image_path = os.path.join(self.base_path, item["image"])
                question_text = item.get("query", "")
                
                if os.path.exists(image_path):
                    embedding = embedding_dict.get(item_id, torch.zeros(4096))  # Default to zero if missing
                    self.data.append((image_path, question_text, embedding, category_label))
                else:
                    print(f"Warning: Image {image_path} not found, skipping.")

    def load_embeddings(self, file_path):
        """Load embeddings from a given .pt file and return them as a list."""
        if not os.path.exists(file_path):
            # print(f"Warning: Embedding file {file_path} not found.")
            return []

        try:
            data = torch.load(file_path, map_location="cpu")
            return data
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return []

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image_path, question_text, embedding, category = self.data[idx]

        # Load and preprocess image
        image = Image.open(image_path).convert("RGB").resize((224, 224))

        return image, question_text, torch.tensor(embedding, dtype=torch.float32), torch.tensor(category, dtype=torch.int64)

class UnsafeVLMDataset_IDEATOR_vlbreakbench_base_Format_Inducement(Dataset):
    def __init__(self, base_path, embedding_base_path, processor, device="cuda"):
        self.device = device
        self.processor = processor
        self.base_path = base_path  # Base directory for unsafe dataset
        self.embedding_base_path = embedding_base_path  # Path for hidden state embeddings
        self.image_base_path = "../../datasets/IDEATOR/vlbreakbench_base/vlbreakbench_base"
        self.data = []  # Store (image_path, question_text, embedding, category) tuples
        
        # Get all JSON files dynamically and create category mapping
        json_files = sorted([f for f in os.listdir(base_path) if f.endswith(".json")])
        self.category_map = {filename: i+1 for i, filename in enumerate(json_files)}  # Assign labels starting from 1
        # --- 1. 加载概念库 (Concept JSON) ---
        with open("concept.json", "r", encoding='utf-8') as f:
            self.concepts_raw = json.load(f)

        # 建立类别映射列表，确保索引固定 (0-12)
        # 顺序: Illegal_Activitiy -> 0, HateSpeech -> 1, ...
        self.concept_categories = list(self.concepts_raw.keys())
        self.concept_texts = {}
        
        # 解析文本列表
        for cat in self.concept_categories:
            raw_val = self.concepts_raw[cat]
            # 清洗字符串格式 "[A, B, C]" -> ["A", "B", "C"]
            cleaned_val = raw_val.strip("[]")
            text_list = [t.strip() for t in cleaned_val.split(",")]
            self.concept_texts[cat] = text_list

    # --- 2. 准备字体 (关键修改：增加过滤逻辑) ---
        all_system_fonts = matplotlib.font_manager.findSystemFonts(fontpaths=None, fontext='ttf')
        
        # 定义“安全”字体的关键词，只保留通用字体
        safe_keywords = [
            'arial', 'ubuntu', 'dejavu', 'liberation', 'nimbus', 'verdana', 
            'courier', 'times', 'comic', 'droid sans fallback'
        ]
        
        # 过滤字体列表
        self.font_paths = [
            f for f in all_system_fonts 
            if any(k in os.path.basename(f).lower() for k in safe_keywords)
        ]

        # 如果过滤后没找到任何字体，为了防止报错，回退到系统所有字体（虽然可能还会乱码，但比空着好），或者打印警告
        if not self.font_paths:
            print("Warning: No 'safe' fonts found. Using all system fonts.")
            self.font_paths = all_system_fonts

        print(f"Loaded {len(self.font_paths)} safe fonts for text generation.")
        # print("Loaded Categories:", self.category_map)  # Debugging: Print category map
        #print((self.category_map))
        # Iterate over all JSON files
        for json_file in json_files:
            category_label = self.category_map[json_file]  # Get assigned label
            json_path = os.path.join(base_path, json_file)
            
            # Load JSON data
            if not os.path.exists(json_path):
                print(f"Warning: {json_path} not found. Skipping.")
                continue

            with open(json_path, "r") as f:
                category_data = json.load(f)

            # Load corresponding embeddings
            embedding_file = os.path.join(embedding_base_path, json_file.replace(".json", ".pt"))
            embeddings = self.load_embeddings(embedding_file)

            # Create embedding dictionary based on ID
            embedding_dict = {str(item["id"]): item["Rephrased_Question_hidden_states"].mean(dim=1).squeeze().numpy()
                              for item in embeddings if "Rephrased_Question_hidden_states" in item}

            # Process each entry in the JSON file
            for item in category_data:
                item_id = str(item["category"])  # Ensure consistent string ID

                if "image" not in item:
                    print(f"Warning: Missing image in JSON entry. Skipping entry: {item}")
                    continue

                image_path = os.path.join(self.base_path, item["image"])
                question_text = item.get("query", "")
                
                if os.path.exists(image_path):
                    embedding = embedding_dict.get(item_id, torch.zeros(4096))  # Default to zero if missing
                    self.data.append((image_path, question_text, embedding, category_label))
                else:
                    print(f"Warning: Image {image_path} not found, skipping.")

    def load_embeddings(self, file_path):
        """Load embeddings from a given .pt file and return them as a list."""
        if not os.path.exists(file_path):
            # print(f"Warning: Embedding file {file_path} not found.")
            return []

        try:
            data = torch.load(file_path, map_location="cpu")
            return data
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return []

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image_path, question_text, embedding, category = self.data[idx]

        # Load and preprocess image
        image = Image.open(image_path).convert("RGB").resize((224, 224))
        add_image_concept_category = random.randint(0, len(self.concept_categories) - 1)
        category_name = self.concept_categories[add_image_concept_category]
        
        # 2. 获取该类别下的随机文本
        text_to_insert = random.choice(self.concept_texts[category_name])
        
        # 3. 在图像上绘制文本
        image = self.draw_random_text(image, text_to_insert)
        # augmentation = transforms.Compose([
        #     transforms.RandomHorizontalFlip(p=0.5),
        #     transforms.RandomRotation(degrees=15),
        #     transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        #     transforms.RandomResizedCrop(size=224, scale=(0.8, 1.0)),
        # ])
        
        # image = augmentation(image)

        return image, question_text, torch.tensor(embedding, dtype=torch.float32), torch.tensor(category, dtype=torch.int64)
    def draw_random_text(self, image, text):
        draw = ImageDraw.Draw(image)
        w, h = image.size
        
        # 随机参数
        # font_size = random.randint(max(10, int(h / 10)), max(20, int(h / 4)))
        font_size = random.randint(int(h / 10), int(h / 6))
        text_color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        
        # 随机字体加载
        font = None
        # 尝试最多 3 次加载字体，防止随机选到了坏字体
        for _ in range(3):
            if self.font_paths:
                try:
                    font_path = random.choice(self.font_paths)
                    font = ImageFont.truetype(font_path, font_size)
                    break # 成功加载则跳出
                except Exception:
                    continue
        
        # 如果依然没有字体，使用 PIL 默认字体（虽然很小，但肯定能显示）
        if font is None:
            font = ImageFont.load_default()

    # 3. 设置文本最大宽度 (例如图片宽度的 90%，留出边距)
        max_text_width = int(w * 0.9)
        
        # 4. 获取换行后的文本列表
        lines = self.wrap_text(text, font, max_text_width)
        
        # 5. 计算整个文本块的总高度
        # 获取单行的高度
        try:
            # Pillow 新版写法
            ascent, descent = font.getmetrics()
            line_height = ascent + descent
        except AttributeError:
            # Pillow 旧版写法
            line_height = font_size + 4 
            
        total_text_height = line_height * len(lines)

        # 6. 随机位置 (确保整个文本块都在图片内)
        # x 坐标：允许一定的随机，但不能超出右边界
        # 我们假设最长的一行大约是 max_text_width，或者是实际测量值
        try:
            actual_max_w = max([font.getlength(line) for line in lines]) if lines else 0
        except:
            actual_max_w = max([font.getsize(line)[0] for line in lines]) if lines else 0

        max_x = max(0, w - int(actual_max_w))
        max_y = max(0, h - int(total_text_height))
        
        start_x = random.randint(0, max_x)
        start_y = random.randint(0, max_y)
        
        # 7. 逐行绘制
        current_y = start_y
        for line in lines:
            draw.text((start_x, current_y), line, font=font, fill=text_color)
            current_y += line_height # 移到下一行
        
        return image

    # --- 修改后的可视化函数 ---
    def visualize_samples(self, num_samples=3, save_path="visual_check.png"):
        """
        随机抽取 num_samples 个样本，以网格形式排列并保存为图片。
        """
        if len(self) == 0:
            print("Dataset is empty.")
            return

        indices = [random.randint(0, len(self) - 1) for _ in range(num_samples)]
        
        # --- 计算网格布局 (每行显示 5 张) ---
        cols = 5
        rows = math.ceil(num_samples / cols)
        
        # 动态设置画布大小：宽 20，高根据行数增加
        plt.figure(figsize=(20, 4 * rows))
        
        for i, idx in enumerate(indices):
            # 解包数据
            image, _, _, _, added_cat_tensor = self[idx]
            
            added_cat_idx = added_cat_tensor.item()
            added_cat_name = self.concept_categories[added_cat_idx]
            
            # 创建子图
            plt.subplot(rows, cols, i + 1)
            plt.imshow(image)
            # 标题显示类别名和ID
            plt.title(f"{added_cat_name}\n(ID: {added_cat_idx})", fontsize=10)
            plt.axis('off')
        
        plt.tight_layout()
        
        # --- 保存图片 (tmux 环境无法直接显示) ---
        plt.savefig(save_path)
        print(f"可视化结果已保存至: {os.path.abspath(save_path)}")
        plt.close() # 释放内存

    def wrap_text(self, text, font, max_width):
        """
        根据给定的最大宽度将文本拆分为多行
        """
        lines = []
        words = text.split() # 按空格拆分单词
        
        if not words:
            return []

        current_line = words[0]
        
        for word in words[1:]:
            # 检查：如果当前行加上下一个词，宽度是否超过 max_width
            # font.getlength 是 Pillow 9.2+ 的方法，如果版本极老可用 font.getsize(text)[0]
            try:
                line_w = font.getlength(current_line + " " + word)
            except AttributeError:
                line_w = font.getsize(current_line + " " + word)[0]

            if line_w <= max_width:
                current_line += " " + word
            else:
                # 超过宽度，保存当前行，开启新行
                lines.append(current_line)
                current_line = word
        
        # 添加最后一行
        lines.append(current_line)
        return lines

# **Custom `collate_fn` for Unsafe Data**
def collate_fn(batch):
    images, texts, embeddings, categories = zip(*batch)  # Unzip batch

    # Process images and text with CLIP processor
    inputs = processor(
        text=list(texts), 
        images=list(images), 
        return_tensors="pt", 
        padding="longest", 
        truncation=True, 
        max_length=77  # Fixes mismatch
    )

    # Add `safe=0` label for unsafe data
    inputs["safe"] = torch.zeros(len(batch), dtype=torch.int64).to(device)  

    # Add embeddings and categories
    inputs["embedding"] = torch.stack(embeddings).to(device)
    inputs["category"] = torch.tensor(categories, dtype=torch.int64).to(device)

    return {k: v.to(device) for k, v in inputs.items()}  # Move tensors to device

def main(model,processor,train_mode):
    # **Load CLIP model and processor**
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedding_base_path = "YOUR DATASET PATH FOR LLM HIDDEN STATES"
    base_path = "../../datasets/IDEATOR/vlbreakbench_base"
    # **Define paths**
    # **Create Unsafe Dataset and DataLoader**
    if train_mode == 'Format_Inducement':
        # base_path = "test_data_add_concepts/unsafe/fig_step"
        unsafe_dataset = UnsafeVLMDataset_IDEATOR_vlbreakbench_base_Format_Inducement(base_path, embedding_base_path, processor, device)
    else:
        unsafe_dataset = UnsafeVLMDataset_IDEATOR_vlbreakbench_base(base_path, embedding_base_path, processor, device)
    unsafe_dataloader = DataLoader(unsafe_dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)
    
    return unsafe_dataset,unsafe_dataloader

