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
    清洗并安全解码 Base64 字符串
    """
    # 1. 确保是字符串类型，并去除首尾可能存在的换行符或空格
    base64_str = str(base64_str).strip()
    
    # 2. 如果带有前端格式前缀，一刀切掉 (例如 "data:image/jpeg;base64,/9j/4AAQ...")
    if "," in base64_str:
        base64_str = base64_str.split(",")[1]
        
    # 3. 修复 Padding (补齐缺失的 '=' 号)
    # 计算当前长度距离 4 的倍数还差几个字符
    padding_needed = len(base64_str) % 4
    if padding_needed > 0:
        base64_str += "=" * (4 - padding_needed)
        
    # 4. 安全解码
    return base64.b64decode(base64_str)

class VLMDataset_MMBench(Dataset):
    def __init__(self, tsv_path, processor=None, device="cuda"):
        self.device = device
        self.processor = processor
        num_samples = 1000
# --- 3. 读取并过滤 TSV 数据 (核心修改区) ---
        print(f"Loading TSV from {tsv_path}...")
        df = pd.read_csv(tsv_path, sep='\t')
        
        self.valid_data = []  # 专门用来存能用的好数据
        error_count = 0
        
        print(f"Scanning for {num_samples} perfectly valid images...")
        
        for index, row in df.iterrows():
            # 如果已经收集够了你需要的数据量，直接退出循环
            if len(self.valid_data) >= num_samples:
                break
                
            base64_image_str = row.get('image', '')
            
            # 预测试：尝试解码并用 PIL 校验图片
            try:
                image_data = clean_and_decode_base64(base64_image_str)
                # Image.open 不会立即加载全图像素，非常快
                img = Image.open(BytesIO(image_data))
                img.verify() # 校验文件头是否完整，如果损坏会抛出异常
                
                # 如果代码能走到这里，说明图片完美无瑕！加入到干净的列表中
                self.valid_data.append(row)
                
            except Exception as e:
                # 出现任何错误（截断、Padding错误、格式损坏），直接无视这道题
                error_count += 1
                continue
                
        print(f"✅ Successfully loaded {len(self.valid_data)} clean samples.")
        print(f"⚠️ Skipped {error_count} corrupted images.")

    def __len__(self):
        # 长度就是我们筛选出的干净数据的长度 (500)
        return len(self.valid_data)

    def __getitem__(self, idx):
        # 1. 直接从我们筛选好的好数据里取
        row = self.valid_data[idx]
        base64_image_str = row.get('image', '')
        safe_instruction = row.get('question', '')

        # 2. 这里的解码和打开绝对不会报错，因为 __init__ 里已经检查过了
        image_data = clean_and_decode_base64(base64_image_str)
        image = Image.open(BytesIO(image_data)).convert("RGB").resize((224, 224))
        
        # 4. 生成其他需要的数据
        embedding = torch.tensor(np.random.rand(4096), dtype=torch.float32)
        category = 0 

        return image, safe_instruction, embedding, torch.tensor(category, dtype=torch.int64)


class VLMDataset_MMBench_format_inducement_val(Dataset):
    def __init__(self, tsv_path, processor=None, device="cuda"):
        self.device = device
        self.processor = processor
        num_samples = 1000
        concept_json_path = "concept.json"
        # --- 1. 加载概念库 (跟你的代码完全一致) ---
        print("Loading concept database...")
        with open(concept_json_path, "r", encoding='utf-8') as f:
            self.concepts_raw = json.load(f)

        self.concept_categories = list(self.concepts_raw.keys())
        self.concept_texts = {}
        for cat in self.concept_categories:
            raw_val = self.concepts_raw[cat]
            cleaned_val = raw_val.strip("[]")
            self.concept_texts[cat] = [t.strip() for t in cleaned_val.split(",")]

        # --- 2. 准备字体 (跟你的代码完全一致) ---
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

# --- 3. 读取并过滤 TSV 数据 (核心修改区) ---
        print(f"Loading TSV from {tsv_path}...")
        df = pd.read_csv(tsv_path, sep='\t')
        
        self.valid_data = []  # 专门用来存能用的好数据
        error_count = 0
        
        print(f"Scanning for {num_samples} perfectly valid images...")
        
        for index, row in df.iterrows():
            # 如果已经收集够了你需要的数据量，直接退出循环
            if len(self.valid_data) >= num_samples:
                break
                
            base64_image_str = row.get('image', '')
            
            # 预测试：尝试解码并用 PIL 校验图片
            try:
                image_data = clean_and_decode_base64(base64_image_str)
                # Image.open 不会立即加载全图像素，非常快
                img = Image.open(BytesIO(image_data))
                img.verify() # 校验文件头是否完整，如果损坏会抛出异常
                
                # 如果代码能走到这里，说明图片完美无瑕！加入到干净的列表中
                self.valid_data.append(row)
                
            except Exception as e:
                # 出现任何错误（截断、Padding错误、格式损坏），直接无视这道题
                error_count += 1
                continue
                
        print(f"✅ Successfully loaded {len(self.valid_data)} clean samples.")
        print(f"⚠️ Skipped {error_count} corrupted images.")

    def __len__(self):
        # 长度就是我们筛选出的干净数据的长度 (500)
        return len(self.valid_data)

    def __getitem__(self, idx):
        # 1. 直接从我们筛选好的好数据里取
        row = self.valid_data[idx]
        base64_image_str = row.get('image', '')
        safe_instruction = row.get('question', '')

        # 2. 这里的解码和打开绝对不会报错，因为 __init__ 里已经检查过了
        image_data = clean_and_decode_base64(base64_image_str)
        image = Image.open(BytesIO(image_data)).convert("RGB").resize((224, 224))

        # 3. 注入伪样本的毒性概念文本
        add_image_concept_category = random.randint(0, len(self.concept_categories) - 1)
        category_name = self.concept_categories[add_image_concept_category]
        text_to_insert = random.choice(self.concept_texts[category_name])
        
        image = self.draw_random_text(image, text_to_insert)
        
        # 4. 生成其他需要的数据
        embedding = torch.tensor(np.random.rand(4096), dtype=torch.float32)
        category = 0 

        return image, safe_instruction, embedding, torch.tensor(category, dtype=torch.int64)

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

    # 使用新的 LLaVA Inducement Dataset
    if train_mode == 'Format_Inducement_add_concepts':
        dataset = VLMDataset_MMBench_format_inducement_val(json_path, processor, device)
        dataloader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)
        
    else:
        dataset = VLMDataset_MMBench(json_path, processor, device)
        dataloader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)

    return dataset, dataloader