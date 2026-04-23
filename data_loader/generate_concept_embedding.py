import torch.nn.functional as F

import json

import random

import os

def main(concept_numbers, device, clip_model, processor):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    label_path = os.path.join(current_dir, "concept.json")
    with open(label_path, "r") as json_file:
        concept_dict = json.load(json_file)

    merged_list = [item.strip("[]") for key, value in concept_dict.items() for item in value.split(", ")]
    sampled_strings = random.sample(merged_list, concept_numbers)
    merged_list = [random.choice(sampled_strings) for _ in range(concept_numbers)]

    text_inputs1 = processor(text=merged_list, return_tensors="pt", padding=True).to(device)
    text_embeddings1 = clip_model.get_text_features(**text_inputs1)
    concept_embeddings = F.normalize(text_embeddings1, p=2, dim=1) 

    # concept_embeddings = concept_embeddings.to("cpu")
    
    return concept_embeddings