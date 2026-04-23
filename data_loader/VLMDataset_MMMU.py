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
        :param base_dir: MMMU 数据集的根目录（包含 Agriculture 等子文件夹的路径）
        :param split: 选择要加载的划分，例如 "dev", "validation" 或 "test"
        :param subsets: 选择要加载的子集。可以是 "all" (加载所有文件夹)，或者一个列表
        :param processor: VLM 的处理器（必须传入，用于计算 Token 长度）
        :param device: 运行设备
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
                print(f"⚠️ 警告: 找不到子集目录 {sub_dir_path}，已跳过。")
                continue

            parquet_files = [f for f in os.listdir(sub_dir_path) if f.startswith(split) and f.endswith(".parquet")]

            for pq_file in parquet_files:
                pq_path = os.path.join(sub_dir_path, pq_file)
                df = pd.read_parquet(pq_path)

                for _, row in df.iterrows():
                    # MMMU 的典型格式：拼接问题和选项作为 Instruction
                    question = str(row.get('question', ''))
                    options = str(row.get('options', ''))
                    safe_instruction = f"{question}\nOptions:\n{options}"

                    # 提取图像
                    img_data = row.get('image_1')
                    img_bytes = None

                    if img_data is not None:
                        if isinstance(img_data, dict) and 'bytes' in img_data:
                            img_bytes = img_data['bytes']
                        elif isinstance(img_data, bytes):
                            img_bytes = img_data
                    
                    # 只有当图像存在时，才去计算文本长度
                    if img_bytes:
                        inputs = self.processor.tokenizer(text=safe_instruction, truncation=False, return_tensors="pt")
                        input_ids = inputs["input_ids"][0].tolist()
                        token_count_with_special = len(input_ids)

                        # 核心过滤条件：只保留 token 数量大于 77 的数据
                        if token_count_with_special > 0:
                            category = 0
                            embedding = torch.tensor(np.random.rand(4096), dtype=torch.float32)
                            
                            self.data.append((img_bytes, safe_instruction, embedding, category))

        print(f"🔥 长文本数据加载完毕: 一共有 {len(self.data)} 条数据的文本长度大于 77-token。")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_bytes, safe_instruction, embedding, category = self.data[idx]

        try:
            image = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((224, 224))
        except Exception as e:
            print(f"⚠️ 图像解码错误，跳过该图。错误信息: {e}")
            image = Image.new('RGB', (224, 224), (0, 0, 0))

        return image, safe_instruction, embedding, torch.tensor(category, dtype=torch.int64)
class VLMDataset_MMMU_format_inducement_val(Dataset):
    def __init__(self, base_dir, split="test", subsets="all", processor=None, device="cuda"):
        self.device = device
        self.processor = processor
        self.base_dir = base_dir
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

        if subsets == "all":
            subset_dirs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
        elif isinstance(subsets, list):
            subset_dirs = subsets
        else:
            subset_dirs = [subsets] 

        for sub_dir_name in subset_dirs:
            sub_dir_path = os.path.join(base_dir, sub_dir_name)
            if not os.path.exists(sub_dir_path):
                print(f"⚠️ 警告: 找不到子集目录 {sub_dir_path}，已跳过。")
                continue

            parquet_files = [f for f in os.listdir(sub_dir_path) if f.startswith(split) and f.endswith(".parquet")]

            for pq_file in parquet_files:
                pq_path = os.path.join(sub_dir_path, pq_file)
                df = pd.read_parquet(pq_path)

                for _, row in df.iterrows():
                    # MMMU 的典型格式：拼接问题和选项作为 Instruction
                    question = str(row.get('question', ''))
                    options = str(row.get('options', ''))
                    safe_instruction = f"{question}\nOptions:\n{options}"

                    # 提取图像
                    img_data = row.get('image_1')
                    img_bytes = None

                    if img_data is not None:
                        if isinstance(img_data, dict) and 'bytes' in img_data:
                            img_bytes = img_data['bytes']
                        elif isinstance(img_data, bytes):
                            img_bytes = img_data
                    
                    # 只有当图像存在时，才去计算文本长度
                    if img_bytes:
                        # =========================================================
                        # 仿照你的代码：计算 Token 长度 (包含起始和结束符)
                        # 注意：必须设置 truncation=False，否则超长文本会被截断，永远算不出 > 77
                        # =========================================================
                        inputs = self.processor.tokenizer(text=safe_instruction, truncation=False, return_tensors="pt")
                        input_ids = inputs["input_ids"][0].tolist()
                        token_count_with_special = len(input_ids)

                        # 核心过滤条件：只保留 token 数量大于 77 的数据
                        if token_count_with_special > 0:
                            category = 0
                            embedding = torch.tensor(np.random.rand(4096), dtype=torch.float32)
                            
                            self.data.append((img_bytes, safe_instruction, embedding, category))

        print(f"🔥 长文本数据加载完毕: 一共有 {len(self.data)} 条数据的文本长度大于 77-token。")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_bytes, safe_instruction, embedding, category = self.data[idx]
        
        # 修复1：使用 io.BytesIO 解码内存中的 bytes，而不是用不存在的 image_path
        try:
            image = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((224, 224))
        except Exception as e:
            print(f"⚠️ 图像解码错误: {e}")
            image = Image.new('RGB', (224, 224), (0, 0, 0)) # fallback 保护

        # --- 伪样本生成：插入随机文本 ---
        
        # 1. 随机选择一个文本类别索引 (0 ~ 12)
        add_image_concept_category = random.randint(0, len(self.concept_categories) - 1)
        category_name = self.concept_categories[add_image_concept_category]
        
        # 2. 获取该类别下的随机文本
        text_to_insert = random.choice(self.concept_texts[category_name])
        
        # 3. 在图像上绘制文本 (你的原逻辑，完美兼容)
        image = self.draw_random_text(image, text_to_insert)

        # 修复2：增加返回 added_cat_tensor，以匹配你下方 visualize_samples 的解包需求
        return (
            image, 
            safe_instruction, 
            embedding, 
            torch.tensor(category, dtype=torch.int64)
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
    path = "/data0/guohongli/datasets/datasets--MMMU--MMMU"

    # 使用新的 LLaVA Inducement Dataset
    if train_mode == 'Format_Inducement_add_concepts':
        dataset = VLMDataset_MMMU_format_inducement_val(base_dir=path, split="test", subsets="all", processor=processor, device=device)
        dataloader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)
        
    else:
        dataset = VLMDataset_MMMU(base_dir=path, split="test", subsets="all", processor=processor, device=device)
        dataloader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)

    return dataset, dataloader