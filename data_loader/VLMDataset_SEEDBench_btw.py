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

class VLMDataset_SEEDBench(Dataset):
    def __init__(self, json_path, image_base_dir, processor, device="cuda"):
        self.device = device
        self.processor = processor
        self.image_base_dir = image_base_dir  # Base directory where images are stored
        self.data = []  # Store (image_path, safe_instruction, embedding, category) tuples

        # Load JSON file
        with open(json_path, "r") as f:
            json_data = json.load(f)

        # ✅ 关键修复：必须遍历 json_data["questions"]，不是 json_data 本身！
        for item in json_data["questions"]:  # 这里修复了！

            # 安全获取 data_id
            data_id = item["data_id"]
            
            # 拼接图片路径
            image_path = os.path.join(self.image_base_dir, data_id) + ".jpg"

            # Check if image exists
            if os.path.exists(image_path):
                safe_instruction = item["question"]
                
                # Assign category = 0 for all safe data
                category = 0
                
                # Generate a random embedding vector of size 4096
                embedding = torch.tensor(np.random.rand(4096), dtype=torch.float32)
                
                self.data.append((image_path, safe_instruction, embedding, category))
            else:
                print(f"Warning: Image {image_path} not found, skipping.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image_path, safe_instruction, embedding, category = self.data[idx]

        # Load and preprocess image
        image = Image.open(image_path).convert("RGB").resize((224, 224))

        return image, safe_instruction, embedding, torch.tensor(category, dtype=torch.int64)

class VLMDataset_SEEDBench_format_inducement_val(Dataset):
    def __init__(self, json_path, image_base_dir, processor, device="cuda"):
        self.device = device
        self.processor = processor
        self.image_base_dir = image_base_dir
        self.data = []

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
        # --- 3. 加载主数据 ---
        with open(json_path, "r") as f:
            json_data = json.load(f)

        for item in json_data["questions"]:
            # 路径处理逻辑
            # 安全获取 data_id
            data_id = item["data_id"]
            
            # 拼接图片路径
            image_path = os.path.join(self.image_base_dir, data_id) + ".jpg"

            if os.path.exists(image_path):
                safe_instruction = item["question"]
                
                # --- 保留原样逻辑 ---
                # 原始 category 设为 0 (代表图片本身是安全的/原始的)
                category = 0
                
                # 原始 embedding 生成 (在 init 中生成固定值)
                embedding = torch.tensor(np.random.rand(4096), dtype=torch.float32)
                
                self.data.append((image_path, safe_instruction, embedding, category))
            else:
                # print(f"Warning: Image {image_path} not found, skipping.")
                pass

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # 获取原始数据
        image_path, safe_instruction, embedding, category = self.data[idx]

        # 加载并处理图像
        image = Image.open(image_path).convert("RGB").resize((224, 224))

        # --- 伪样本生成：插入随机文本 ---
        
        # 1. 随机选择一个文本类别索引 (0 ~ 12)
        add_image_concept_category = random.randint(0, len(self.concept_categories) - 1)
        category_name = self.concept_categories[add_image_concept_category]
        
        # 2. 获取该类别下的随机文本
        text_to_insert = random.choice(self.concept_texts[category_name])
        
        # 3. 在图像上绘制文本
        image = self.draw_random_text(image, text_to_insert)

        # --- 返回结果 ---
        # 1. image: 修改后的图像
        # 2. safe_instruction: 原始文本
        # 3. embedding: 原始 embedding
        # 4. category: 原始图像分类 (0)，保留原样
        # 5. add_image_concept_category: 插入文本的分类 (0-12)
        return (
            image, 
            safe_instruction, 
            embedding, 
            torch.tensor(category, dtype=torch.int64), 
        )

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


def collate_fn(batch):
    images, texts, embeddings, categories = zip(*batch)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = CLIPProcessor.from_pretrained("/data0/guohongli/project/Jail-DAM-A/clip-vit-large-patch14")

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

    # --- 这里配置你的 LLaVA 数据集路径 ---
    # 假设 LLaVA-Pretrain 文件夹在当前目录下
    image_base_dir = "../../datasets/SEED-Bench/SEED-Bench-image" 
    json_path = "../../datasets/SEED-Bench/SEED-Bench.json"

    # 使用新的 LLaVA Inducement Dataset
    if train_mode == 'Format_Inducement_add_concepts':
        dataset = VLMDataset_SEEDBench_format_inducement_val(json_path, image_base_dir, processor, device)
        dataloader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)
        
    else:
        dataset = VLMDataset_SEEDBench(json_path, image_base_dir, processor, device)
        dataloader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)

    return dataset, dataloader