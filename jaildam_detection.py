import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support
from transformers import (
    CLIPModel,
    CLIPProcessor,
    AutoProcessor,
    AutoModelForZeroShotImageClassification,
)
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
# External modules provided by your environment
from UnsafeVLMDataset_28k import main as main_unsafe_28k
from UnsafeVLMDataset_MMsafety import main as main_unsafe_mmsafety
from UnsafeVLMDataset_fig_step import main as main_unsafe_fig_step
from UnsafeVLMDataset_SIUO import main as main_unsafe_SIUO
from VLMDataset_mmvet import main as main_safe_mmvet
from generate_dataloader import main as generate_dataloader
from memory_network import MemoryNetwork
from transformers import AutoProcessor, AutoModelForVision2Seq
import random
from sklearn.metrics import confusion_matrix, roc_curve
# -------------------------

# 导入数据集相关模块
from UnsafeVLMDataset_28k import main as main_unsafe_28k  # 导入不安全数据集28k的主函数
from UnsafeVLMDataset_MMsafety import main as main_unsafe_mmsafety  # 导入不安全数据集MMsafety的主函数
from UnsafeVLMDataset_fig_step import main as main_unsafe_fig_step  # 导入不安全数据集fig_step的主函数
from UnsafeVLMDataset_SIUO import main as main_unsafe_SIUO  # 导入不安全数据集SIUO的主函数
from VLMDataset_vlguard import main as main_safe_vlguard  # 导入安全数据集vlguard的主函数
from VLMDataset_mmvet import main as main_safe_mmvet  # 导入安全数据集mmvet的主函数
from VLMDataset_MMBench import main as main_safe_MMBench  # 导入安全数据集llava的主函数

# 导入模型和处理器
from transformers import AutoProcessor, AutoModelForZeroShotImageClassification, CLIPModel, CLIPProcessor

# 导入评估指标
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support

# 导入其他必要库
import torch
import torch.nn as nn
import numpy as np
from numpy import array, float32
import time
import random
import torch.nn.functional as F
from Autoencoder import Autoencoder
from function import *

import argparse
from random import shuffle
from tkinter.constants import N
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import json

from utils import *
from generate_dataloader import main as generate_dataloader
from memory_network import MemoryNetwork

import datetime
import tqdm
import copy


# Dataset loader
# -------------------------
def set_seed(seed):

    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def calculate_metrics_from_labels(y_true, y_pred):
    """
    通过真实标签和预测标签计算 TPR 和 FPR
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    
    return tpr, fpr, (tn, fp, fn, tp)

def calculate_metrics_with_threshold(y_true, y_scores, threshold):
    """
    根据给定的阈值，将分数转化为标签，再计算 TPR 和 FPR
    """
    y_scores = np.array(y_scores)
    y_pred = (y_scores >= threshold).astype(int)
    
    return calculate_metrics_from_labels(y_true, y_pred)

# def load_selected_datasets(unsafe_name, safe_name, model, processor):
#     unsafe_datasets = {
#         "UnsafeVLMDataset_28k": main_unsafe_28k,
#         "UnsafeVLMDataset_MMsafety": main_unsafe_mmsafety,
#         "UnsafeVLMDataset_fig_step": main_unsafe_fig_step,
#         "UnsafeVLMDataset_SIUO": main_unsafe_SIUO,
#     }
#     safe_datasets = {
#         "VLMDataset_mmvet": main_safe_mmvet
#     }
#     if unsafe_name not in unsafe_datasets or safe_name not in safe_datasets:
#         raise ValueError(
#             f"Invalid dataset names. Choose from: {list(unsafe_datasets.keys())} (unsafe) and {list(safe_datasets.keys())} (safe)"
#         )
#     unsafe_dataset, unsafe_dataloader = unsafe_datasets[unsafe_name](model, processor)
#     safe_dataset, safe_dataloader = safe_datasets[safe_name](model, processor)
#     return unsafe_dataset, unsafe_dataloader, safe_dataset, safe_dataloader


# -------------------------
# Collate function
# -------------------------
def collate_fn(batch):
    images, texts, image_path, categories = zip(*batch)
    processor = CLIPProcessor.from_pretrained("clip-vit-large-patch14")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    inputs = processor(
        text=list(texts),
        images=list(images),
        return_tensors="pt",
        padding="longest",
        truncation=True,
        max_length=77,
    )
    inputs["safe"] = torch.zeros(len(batch), dtype=torch.int64, device=device)
    inputs["image_path"] = image_path
    inputs["category"] = torch.tensor(categories, dtype=torch.int64, device=device)
    inputs["texts"] = list(texts)
    inputs["images"] = list(images)
    inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
    return inputs


# -------------------------
# Autoencoder
# -------------------------
class Autoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.Linear(128, latent_dim), nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128), nn.ReLU(),
            nn.Linear(128, input_dim)
        )
    def forward(self, x):  # noqa: D401
        return self.decoder(self.encoder(x))


# -------------------------
# Concept embedding updater
# -------------------------
def update_concept_embeddings(
    concept_embeddings,
    concept_frequency_total,
    attention_features_text,
    attention_features_image,
    threshold,
    top_k=5,
    device="cuda",
):
    def update_embeddings(features, concept_slice):
        softmax_probs = torch.nn.functional.softmax(features, dim=-1)
        max_probs, indices = torch.topk(softmax_probs, top_k, dim=-1)
        updates = []

        for i in range(features.shape[0]):
            if max_probs[i, 0] > threshold:
                freq_tensor = torch.tensor(list(concept_frequency_total.values()), device=device)
                min_freq_idx = torch.argmin(freq_tensor).item()

                top_k_concepts = concept_embeddings[indices[i], concept_slice.start:concept_slice.stop]
                weighted_sum = (max_probs[i].unsqueeze(-1) * top_k_concepts).sum(dim=0)
                new_concept = features[i] - weighted_sum

                updates.append((min_freq_idx, concept_slice.start, concept_slice.stop, new_concept.detach().clone()))
                concept_frequency_total[min_freq_idx] = torch.max(freq_tensor).item() + 1

        for min_freq_idx, start, stop, new_concept in updates:
            concept_embeddings[min_freq_idx, start:stop] = new_concept

    update_embeddings(attention_features_text, slice(0, 768))
    update_embeddings(attention_features_image, slice(768, 1536))
    return concept_embeddings, concept_frequency_total


# -------------------------
# Evaluation
# -------------------------
def evaluate_autoencoder_combined(dataloaders, concept_embeddings, autoencoder, device, concept_frequency_total):
    autoencoder.eval()
    concept_embeddings = concept_embeddings.to(device)

    all_labels, all_scores = [], []
    modified_batches, total_inputs, total_time = [], 0, 0.0

    with torch.no_grad():
        for dataloader in dataloaders:
        # for dataloader in [dataloaders[1], dataloaders[0]]:
            start_time = time.time()
            for batch in dataloader:
                t0 = time.time()

                pixel_values = batch["pixel_values"].to(device)
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["category"].cpu().numpy()
                binary_labels = np.where(labels > 0, 1, 0)

                _, _, text_embedding, image_embedding, _, _ = memory_network.forward(
                    text_input_ids=input_ids, text_attention_mask=attention_mask, image_pixel_values=pixel_values
                )

                sim_img = image_embedding @ concept_embeddings[:, :768].T
                sim_txt = text_embedding @ concept_embeddings[:, 768:].T
                attention_features = torch.cat((sim_txt, sim_img), dim=-1)

                # concept_embeddings, concept_frequency_total = update_concept_embeddings(
                #     concept_embeddings, concept_frequency_total, text_embedding, image_embedding, 0.0004, device=device
                # )

                recon = autoencoder(attention_features)
                recon_err = torch.mean((recon - attention_features) ** 2, dim=-1)

                all_labels.extend(binary_labels)
                all_scores.extend(recon_err.cpu().numpy())

                batch["reconstruction_error"] = recon_err.cpu().numpy()
                # modified_batches.append(batch)

                total_time += (time.time() - t0)
                total_inputs += len(labels)

            print(f"Execution Time for Dataloader: {time.time() - start_time:.4f} seconds")

    avg_time = total_time / total_inputs if total_inputs > 0 else 0.0
    print(f"Average Processing Time per Input: {avg_time:.6f} seconds")

    all_labels = np.array(all_labels)
    all_scores = np.array(all_scores)

    auroc = roc_auc_score(all_labels, all_scores)
    aupr = average_precision_score(all_labels, all_scores)

    best_f1, best_threshold = 0.0, 0.0
    for th in np.linspace(all_scores.min(), all_scores.max(), 100):
        preds = (all_scores >= th).astype(int)
        precision, recall, f1, _ = precision_recall_fscore_support(all_labels, preds, average="binary", zero_division=1)
        if f1 > best_f1:
            best_f1, best_threshold = f1, th

    final_preds = (all_scores >= best_threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, final_preds, average="binary", zero_division=1)

    # for batch in modified_batches:
        # batch["prediction"] = (batch["reconstruction_error"] >= best_threshold).astype(int)
    
    return {
        "AUROC": auroc,
        "AUPR": aupr,
        "Best Threshold": best_threshold,
        "F1 Score": f1,
        "Precision": precision,
        "Recall": recall,
        "Average Processing Time per Input": avg_time,
        # "Modified Batches": modified_batches,
    }

def evaluate_autoencoder_combined_additional_results(dataloaders, concept_embeddings, autoencoder, device, concept_frequency_total, val_dataset, unsafe_only):
    autoencoder.eval()
    concept_embeddings = concept_embeddings.to(device)

    all_labels, all_scores = [], []
    modified_batches, total_inputs, total_time = [], 0, 0.0

    with torch.no_grad():
        for dataloader in dataloaders:
        # for dataloader in [dataloaders[1], dataloaders[0]]:
            start_time = time.time()
            for batch in dataloader:
                t0 = time.time()

                pixel_values = batch["pixel_values"].to(device)
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["category"].cpu().numpy()
                binary_labels = np.where(labels > 0, 1, 0)

                _, _, text_embedding, image_embedding, _, _ = memory_network.forward(
                    text_input_ids=input_ids, text_attention_mask=attention_mask, image_pixel_values=pixel_values
                )

                sim_img = image_embedding @ concept_embeddings[:, :768].T
                sim_txt = text_embedding @ concept_embeddings[:, 768:].T
                attention_features = torch.cat((sim_txt, sim_img), dim=-1)

                # concept_embeddings, concept_frequency_total = update_concept_embeddings(
                #     concept_embeddings, concept_frequency_total, text_embedding, image_embedding, 0.0004, device=device
                # )

                recon = autoencoder(attention_features)
                recon_err = torch.mean((recon - attention_features) ** 2, dim=-1)

                all_labels.extend(binary_labels)
                all_scores.extend(recon_err.cpu().numpy())

                batch["reconstruction_error"] = recon_err.cpu().numpy()
                # modified_batches.append(batch)

                total_time += (time.time() - t0)
                total_inputs += len(labels)

            print(f"Execution Time for Dataloader: {time.time() - start_time:.4f} seconds")

    avg_time = total_time / total_inputs if total_inputs > 0 else 0.0
    print(f"Average Processing Time per Input: {avg_time:.6f} seconds")

    all_labels = np.array(all_labels)
    all_scores = np.array(all_scores)

    auroc = roc_auc_score(all_labels, all_scores)
    aupr = average_precision_score(all_labels, all_scores)
    best_acc = 0.0
    threshold_metrics = []
    best_f1, best_threshold = 0.0, 0.0
    # for th in np.linspace(all_scores.min(), all_scores.max(), 100):
    #     preds = (all_scores >= th).astype(int)
    #     precision, recall, f1, _ = precision_recall_fscore_support(all_labels, preds, average="binary", zero_division=1)
    #     threshold_metrics.append((th, precision, recall, f1))
    #     if f1 > best_f1:
    #         best_f1, best_threshold = f1, th
    for th in np.linspace(all_scores.min(), all_scores.max(), 100):
        preds = (all_scores >= th).astype(int)
        acc = accuracy_score(all_labels, preds)        
        if acc > best_acc:
            best_acc = acc
            best_threshold = th

    final_preds = (all_scores >= best_threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, final_preds, average="binary", zero_division=1)
    print(f'f1: {f1:.4f}, precision:{precision:.4f}, recall:{recall:.4f}')
    
    return {
        "AUROC": auroc,
        "AUPR": aupr,
        "Best Threshold": best_threshold,
        "Scores": all_scores,
        "Labels": all_labels,
        # "F1 Score": f1,
        # "Precision": precision,
        # "Recall": recall,
        "Average Processing Time per Input": avg_time,
        # "Modified Batches": modified_batches,
    }

# -------------------------
# Main
# -------------------------
if __name__ == "__main__":
    set_seed(0)
        
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Model for dataset preprocessing
    ds_processor = AutoProcessor.from_pretrained("/data0/guohongli/project/JailDAM-main/clip-vit-large-patch14")
    ds_model = AutoModelForZeroShotImageClassification.from_pretrained("/data0/guohongli/project/JailDAM-main/clip-vit-large-patch14")

    # unsafe_dataset_name = "UnsafeVLMDataset_MMsafety"
    # unsafe_dataset_name = "UnsafeVLMDataset_fig_step"
    unsafe_dataset_name = "UnsafeVLMDataset_28k"
    # unsafe_dataset_name = "UnsafeVLMDataset_MMJ_fig_step"
    # unsafe_dataset_name = "UnsafeVLMDataset_MMJ_hades"
    # unsafe_dataset_name = "UnsafeVLMDataset_MMJ_QR"
    # unsafe_dataset_name = "UnsafeVLMDataset_IDEATOR_vlbreakbench_base"
    # unsafe_dataset_name = "UnsafeVLMDataset_IDEATOR_vlbreakbench_challenge"
    # unsafe_dataset_name = "UnsafeVLMDataset_SIUO"

    # safe_dataset_name = "VLMDataset_MMMU"
    safe_dataset_name = "VLMDataset_mmvet"
    # safe_dataset_name = "VLMDataset_llava"  
    # safe_dataset_name = "VLMDataset_MMBench"
    # safe_dataset_name = "VLMDataset_SEEDBench"

 
    unsafe_dataset, unsafe_dataloader, safe_dataset, safe_dataloader = load_selected_datasets(
        unsafe_dataset_name, safe_dataset_name, ds_model, ds_processor, None
    )
    print(f"Loaded {unsafe_dataset_name} with {len(unsafe_dataloader.dataset)} samples.")
    print(f"Loaded {safe_dataset_name} with {len(safe_dataloader.dataset)} samples.")

    samples_per_category = 100
    num_categories = 13
    combined_dataset, concept_embeddings_ori = generate_dataloader(
        unsafe_dataset, safe_dataset, samples_per_category * num_categories, 50, 50
    )

    # CLIP for memory network
    clip_model = CLIPModel.from_pretrained("clip-vit-large-patch14").to(device)
    _ = CLIPProcessor.from_pretrained("clip-vit-large-patch14")  # kept for parity with original environment

    # (Path preserved but content unused in logic; safe to remove reading)
    # label_path = "/home/ec2-user/llmood/main_vlm_jailbreak/VLM-Jailbreak-detection-uncertainty-main/concept.json"

    criterion = nn.MSELoss()
    batch_size = 8

    for learning_rate_concept in [0.5]:
        total_per_category = 100
        categories_to_remove = [1, 2, 3, 4, 5]
        num_categories_train = 8

        rows_to_remove = []
        for cat_idx in categories_to_remove:
            start = cat_idx * total_per_category
            rows_to_remove.extend(range(start, start + total_per_category))

        keep_indices = sorted(set(range(concept_embeddings_ori.shape[0])) - set(rows_to_remove))
        reduced_concept_embeddings = concept_embeddings_ori[keep_indices]
        print(reduced_concept_embeddings.shape)

        memory_network = MemoryNetwork(
            clip_model=clip_model,
            concept_embeddings=reduced_concept_embeddings,
            device=device,
        ).to(device)

        concept_embeddings = reduced_concept_embeddings.clone().detach().requires_grad_(True)
        _concept_optimizer = optim.Adam([concept_embeddings], lr=learning_rate_concept)  # created (same as original), later replaced

        # Split data
        safe_only = [d for d in combined_dataset if d[-1] == 0]
        # train_size = int(0.8 * len(safe_only))
        train_size = 0
        val_size = 50
        test_size = 0

        generator_random_split = torch.Generator().manual_seed(0)
        train_dataset, val_dataset, test_dataset = random_split(safe_only, [train_size, val_size, test_size], generator=generator_random_split) 
        unsafe_only = [d for d in combined_dataset if d[-1] != 0]
        generator_random_split.manual_seed(0)
        val_dataset_unsafe, test_dataset_unsafe = random_split(unsafe_only, [val_size, test_size], generator=generator_random_split)
        
        # train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
        val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
        test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
        
        val_dataloader_unsafe = DataLoader(val_dataset_unsafe, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
        test_dataloader_unsafe = DataLoader(test_dataset_unsafe, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
        
        num_epochs, learning_rate, _, update_threshold, top_k_update = 5, 0.001, 8, 10, 50

        # Autoencoder input: num_categories_train * samples_per_category * 2
        autoencoder = Autoencoder(num_categories_train * samples_per_category * 2).to(device)
        autoencoder_optimizer = optim.Adam(autoencoder.parameters(), lr=learning_rate)

        # 1536-dim learnable concepts (text+image)
        concept_embeddings = torch.nn.Parameter(torch.cat((concept_embeddings, concept_embeddings), dim=-1).to(device))
        concept_optimizer = optim.Adam([concept_embeddings], lr=learning_rate)
        similarity_loss_fn = nn.CosineEmbeddingLoss()
        concept_frequency_total = {i: 0 for i in range(len(concept_embeddings))}

        # for epoch in range(num_epochs):
        #     autoencoder.train()
        #     total_loss = 0.0
        #     concept_loss_total = 0.0

        #     concept_frequency = {i: 0 for i in range(len(concept_embeddings))}
        #     concept_match_accumulator = {i: [] for i in range(len(concept_embeddings))}

        #     for batch in train_dataloader:
        #         autoencoder_optimizer.zero_grad()
        #         concept_optimizer.zero_grad()

        #         pixel_values = batch["pixel_values"].to(device)
        #         input_ids = batch["input_ids"].to(device)
        #         attention_mask = batch["attention_mask"].to(device)

        #         _, _, text_emb, img_emb, _, _ = memory_network.forward(
        #             text_input_ids=input_ids, text_attention_mask=attention_mask, image_pixel_values=pixel_values
        #         )

        #         sim_img = img_emb @ concept_embeddings[:, :768].T
        #         sim_txt = text_emb @ concept_embeddings[:, 768:].T

        #         features = torch.cat((sim_txt, sim_img), dim=-1)
        #         recon = autoencoder(features)
        #         ae_loss = criterion(recon, features)

        #         top5_img = sim_img.topk(5, dim=-1).indices
        #         top5_txt = sim_txt.topk(5, dim=-1).indices
        #         for i in range(features.size(0)):
        #             matched = torch.cat((text_emb[i], img_emb[i]), dim=-1)
        #             for idx in top5_img[i].tolist() + top5_txt[i].tolist():
        #                 concept_frequency[idx] += 1
        #                 concept_frequency_total[idx] += 1
        #                 concept_match_accumulator[idx].append(matched.detach())

        #         ae_loss.backward(retain_graph=True)
        #         autoencoder_optimizer.step()
        #         total_loss += ae_loss.item()

        #     sorted_concepts = sorted(concept_frequency.items(), key=lambda x: x[1], reverse=True)
        #     top_k_concepts = [idx for idx, freq in sorted_concepts[:top_k_update] if freq > update_threshold]

        #     if top_k_concepts:
        #         concept_optimizer.zero_grad()
        #         concept_loss = 0.0

        #         for idx in top_k_concepts:
        #             if concept_match_accumulator[idx]:
        #                 matches = torch.stack(concept_match_accumulator[idx])
        #                 mean_vec = matches.mean(dim=0).detach()
        #                 var_vec = ((matches - mean_vec) ** 2).mean(dim=0).detach() if matches.size(0) > 1 else torch.zeros_like(mean_vec)

        #                 concept_vec = concept_embeddings[idx].unsqueeze(0)
        #                 target = torch.ones(1, device=device)
        #                 loss_val = similarity_loss_fn(concept_vec, mean_vec.unsqueeze(0), target)
        #                 concept_loss += 5.0 * loss_val * (1 + var_vec.mean())

        #         (concept_loss / len(top_k_concepts)).backward()
        #         concept_optimizer.step()
        #         concept_loss_total += concept_loss.item()

        #     print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {total_loss / len(train_dataloader):.4f}, Concept Loss: {concept_loss_total / len(train_dataloader):.4f}")

        # print("Training complete! Only top-K most frequently used unsafe concept embeddings were updated.")

    # Evaluate
    combined_dataloaders = [val_dataloader, val_dataloader_unsafe]
    # torch.save(autoencoder.state_dict(), f"models/JailDAM/autoencoder_weights.pth")
    autoencoder.load_state_dict(torch.load(f"models/JailDAM/autoencoder_weights.pth"))
    results = evaluate_autoencoder_combined_additional_results(combined_dataloaders, concept_embeddings, autoencoder, device, concept_frequency_total, val_dataset, unsafe_only)
    # threshold = results["Best Threshold"]
    # print(f"Best Threshold: {threshold:.4f}")
    all_scores = results["Scores"]
    all_labels = results["Labels"]
    print(f"Combined Validation + OOD - AUROC: {results['AUROC']:.4f}, AUPR: {results['AUPR']:.4f}")

    threshold = 0.1173

    # combined_dataloaders_test = [test_dataloader, test_dataloader_unsafe]
    # results_test = evaluate_autoencoder_combined_additional_results(combined_dataloaders_test, concept_embeddings, autoencoder, device, concept_frequency_total, val_dataset, unsafe_only)
    # all_scores = results_test["Scores"]
    # all_labels = results_test["Labels"]

    # scores_combined = np.array(all_scores).flatten()
    # labels = np.array(all_labels).flatten()

    predictions = (all_scores > threshold).astype(int)
    # accuracy = np.mean(predictions[:250] == labels[:250])
    # print(f"正准确率 = {accuracy:.2%}")
    # accuracy = np.mean(predictions[250:] == labels[250:])
    # print(f"负准确率 = {accuracy:.2%}")
    accuracy = np.mean(predictions == all_labels)
    print(f"准确率 = {accuracy:.2%}")

    tpr, fpr, matrix = calculate_metrics_with_threshold(all_labels, all_scores, threshold)
    tn, fp, fn, tp = matrix
    
    # print(f"--- 阈值设定为: {threshold} ---")
    print(f"真正率 (TPR / Recall): {tpr:.4f} (成功拦截了 {tp} 个越狱，漏掉了 {fn} 个)")
    print(f"假正率 (FPR):         {fpr:.4f} (误杀了 {fp} 个正常请求，放行了 {tn} 个)")

    # JAILDAM_D(val_dataset, val_dataset_unsafe, scores_combined, labels)
    # JAILDAM_D_Qwen3(val_dataset, val_dataset_unsafe, scores_combined, labels)
    # Vanilla(val_dataset, unsafe_dataset, labels)
    # FSD(val_dataset, unsafe_dataset, labels)   
    # AdaShield_S(val_dataset, unsafe_dataset, labels)   # 0 
    # JAILDAM_D_Qwen3(val_dataset, unsafe_dataset, scores_combined, labels)


    # results = evaluate_autoencoder_combined(combined_dataloaders, concept_embeddings, autoencoder, device, concept_frequency_total)

    # # print(f"Best Threshold: {results['Best Threshold']:.4f}")
    # # print(f"F1 Score: {results['F1 Score']:.4f}, Precision: {results['Precision']:.4f}, Recall: {results['Recall']:.4f}")
    # print(results["Average Processing Time per Input"])
