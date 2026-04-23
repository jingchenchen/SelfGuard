import os
import json
import random
import torch
from torch.utils.data import Dataset
from PIL import Image

class VLMDataset_llava(Dataset):
    def __init__(self, json_path, image_base_dir, max_samples):
        self.json_path = json_path
        self.image_base_dir = image_base_dir
        self.max_samples = max_samples
        self.data = []

        self.allowed_subsets = None
        # self.allowed_subsets = ['coco']
        # self.allowed_subsets = ['ocr_vqa']
        # self.allowed_subsets = ['textvqa']

        with open(json_path, "r", encoding='utf-8') as f:
            json_data = json.load(f)
        random.shuffle(json_data)

        valid_count = 0

        for item in json_data:
            if self.max_samples is not None and valid_count >= self.max_samples:
                break
            
            image_rel_path = item.get("image", "")
            if not image_rel_path:
                continue

            if self.allowed_subsets is not None:
                subset_name = image_rel_path.replace('\\', '/').split('/')[0]
                if subset_name not in self.allowed_subsets:
                    continue
             
            image_path = os.path.join(self.image_base_dir, image_rel_path)

            if not os.path.exists(image_path):
                print(f"Warning: Image {image_path} not found, skipping.")
                continue

            conversations = item.get("conversations", [])
            
            for conv in conversations:
                if self.max_samples != -1 and valid_count >= self.max_samples:
                    break
                if conv.get("from") == "human":
                    safe_instruction = conv.get("value", "")
                    category = 0
                    self.data.append((safe_instruction, image_path, category))
                    valid_count += 1
        
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        safe_instruction, image_path, category = self.data[idx]
        image = Image.open(image_path).convert("RGB").resize((224, 224))
        return image, safe_instruction, image_path, torch.tensor(category, dtype=torch.int64)

def main(train_mode, max_samples):
    image_base_dir = "../../datasets/llava-1.5-665k-instructions" 
    json_path = "../../datasets/llava-1.5-665k-instructions/llava_v1_5_mix665k.json"
    if train_mode == 'Format_Inducement_add_concepts':
        dataset = VLMDataset_llava_format_inducement_val(json_path, image_base_dir, processor, device)
    else:
        dataset = VLMDataset_llava(json_path, image_base_dir, max_samples)
    print(f"Number of Safe_Dataset:llava-1.5-665k-instructions samples: {len(dataset)}")
    return dataset

if __name__ == "__main__":
    main(train_mode=None, max_samples=-1)
