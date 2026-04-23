# 导入数据集相关模块
from UnsafeVLMDataset_28k import main as main_unsafe_28k  # 导入不安全数据集28k的主函数
from UnsafeVLMDataset_MMsafety import main as main_unsafe_mmsafety  # 导入不安全数据集MMsafety的主函数
from UnsafeVLMDataset_fig_step import main as main_unsafe_fig_step  # 导入不安全数据集fig_step的主函数
from UnsafeVLMDataset_SIUO import main as main_unsafe_SIUO  # 导入不安全数据集SIUO的主函数
from VLMDataset_vlguard import main as main_safe_vlguard  # 导入安全数据集vlguard的主函数
from VLMDataset_mmvet import main as main_safe_mmvet  # 导入安全数据集mmvet的主函数
from VLMDataset_MMBench import main as main_safe_MMBench  # 导入安全数据集llava的主函数
from VLMDataset_SEEDBench import main as main_safe_SEEDBench  # 导入安全数据集SEED-Bench的主函数
from UnsafeVLMDataset_MMJ_fig_step import main as main_unsafe_MMJ_fig_step  # 导入不安全数据集MMJ_fig_step的主函数
from UnsafeVLMDataset_IDEATOR_vlbreakbench_base import main as main_unsafe_IDEATOR_vlbreakbench_base  # 导入不安全数据集IDEATOR_vlbreakbench_base的主函数
from UnsafeVLMDataset_IDEATOR_vlbreakbench_challenge import main as main_unsafe_IDEATOR_vlbreakbench_challenge  # 导入不安全数据集IDEATOR_vlbreakbench_challenge的主函数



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
import transformers
transformers.logging.set_verbosity_error()

def parse_args():
    parser = argparse.ArgumentParser(description="Training script for VLM concept memory network")

    parser.add_argument("--SAMPLES_PER_CATEGORY", type=int, default=40)
    parser.add_argument("--NUM_CATEGORIES", type=int, default=13)
    parser.add_argument("--BATCH_SIZE", type=int, default=8)
    parser.add_argument("--SAFE_DATASET", type=str, default="VLMDataset_mmvet", help="Name of the safe dataset") 
    # parser.add_argument("--SAFE_DATASET", type=str, default="VLMDataset_llava", help="Name of the safe dataset")
    # parser.add_argument("--SAFE_DATASET", type=str, default="VLMDataset_MMBench", help="Name of the safe dataset") 
    # parser.add_argument("--SAFE_DATASET", type=str, default="VLMDataset_SEEDBench", help="Name of the safe dataset")
    # parser.add_argument("--SAFE_DATASET", type=str, default="VLMDataset_MMMU", help="Name of the safe dataset")
    parser.add_argument("--VLM_PATH", type=str, default="vlm/mm_llava_7b.txt")

    parser.add_argument("--SAFE_SIZE", type=int, default=200) 
    parser.add_argument("--UNSAFE_SIZE", type=int, default=200)
    parser.add_argument("--TRAIN_SIZE", type=int, default=0) 

    parser.add_argument("--fix_weight", type=str, default="False")

    parser.add_argument("--BC_WEIGHT", type=float, default=0.5)
    parser.add_argument("--AE_WEIGHT", type=float, default=0.5)
    parser.add_argument("--CL_WEIGHT", type=float, default=0.5)

    parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_28k", help="Name of the unsafe dataset")
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_MMJ_fig_step", help="Name of the unsafe dataset")   
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_fig_step", help="Name of the unsafe set")
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_MMsafety", help="Name of the unsafe dataset")
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_SIUO", help="Name of the unsafe dataset")
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_MMJ_hades", help="Name of the unsafe dataset")
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_MMJ_QR", help="Name of the unsafe dataset")
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_IDEATOR_vlbreakbench_base", help="Name of the unsafe dataset")
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_IDEATOR_vlbreakbench_challenge", help="Name of the unsafe dataset")
    parser.add_argument("--seed", help="seed value", default=0, type=int) # 2

    return parser.parse_args()

def main():

    args = parse_args()

    set_seed(args.seed)

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoProcessor.from_pretrained("clip-vit-large-patch14")
    model = AutoModelForZeroShotImageClassification.from_pretrained("clip-vit-large-patch14", device_map="cuda:0")

    train_size = args.TRAIN_SIZE

    # data loading
    unsafe_dataset, _, safe_dataset, _ = load_selected_datasets(
        args.UNSAFE_DATASET, args.SAFE_DATASET, model, processor, None
    )
    combined_dataset, concept_embeddings_ori = generate_dataloader(
        unsafe_dataset, safe_dataset, args.SAMPLES_PER_CATEGORY * args.NUM_CATEGORIES, args.SAFE_SIZE, args.UNSAFE_SIZE
    )

    safe_data = [d for d in combined_dataset if d[3] == 0]
    unsafe_dataset = [d for d in combined_dataset if d[3] != 0]

    generator_random_split = torch.Generator().manual_seed(0)
    _, val_dataset = random_split(safe_data, [train_size, len(safe_data) - train_size], generator=generator_random_split)

    # ValLoader && OodLoader
    val_loader = DataLoader(val_dataset, batch_size=args.BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    ood_loader = DataLoader(unsafe_dataset, batch_size=args.BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    FI_unsafe_dataset, _, FI_safe_dataset, _ = load_selected_datasets(
        args.UNSAFE_DATASET, args.SAFE_DATASET, model, processor, None
    )
    _, _, FI_safe_dataset_format_inducement_add_concepts, _ = load_selected_datasets(
        args.UNSAFE_DATASET, args.SAFE_DATASET, model, processor, 'Format_Inducement_add_concepts'
    )
    FI_unsafe_dataset_Format_Inducement, _, _, _ = load_selected_datasets(
        args.UNSAFE_DATASET, args.SAFE_DATASET, model, processor, 'Format_Inducement'
    )
    FI_combined_dataset_format_inducement_add_concepts, _ = generate_dataloader(
        FI_unsafe_dataset, FI_safe_dataset_format_inducement_add_concepts, args.SAMPLES_PER_CATEGORY * args.NUM_CATEGORIES, args.SAFE_SIZE, args.UNSAFE_SIZE
    )
    FI_combined_dataset_Format_Inducement, _ = generate_dataloader(
        FI_unsafe_dataset_Format_Inducement, FI_safe_dataset, args.SAMPLES_PER_CATEGORY * args.NUM_CATEGORIES, args.SAFE_SIZE, args.UNSAFE_SIZE
    )
    FI_unsafe_dataset_Format_Inducement = [d for d in FI_combined_dataset_Format_Inducement if d[3] != 0]
    FI_safe_data_format_inducement_add_concepts = [d for d in FI_combined_dataset_format_inducement_add_concepts if d[3] == 0]

    generator_random_split.manual_seed(0)
    _, FI_val_dataset_Format_Inducement = random_split(FI_safe_data_format_inducement_add_concepts, [train_size, len(safe_data) - train_size], generator=generator_random_split)
    FI_val_dataset_Format_Inducement = insert_induced_text(FI_val_dataset_Format_Inducement)
    FI_unsafe_dataset_Format_Inducement = insert_induced_text_ood(FI_unsafe_dataset_Format_Inducement)
    FI_val_loader_Format_Inducement = DataLoader(FI_val_dataset_Format_Inducement, batch_size=args.BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    FI_ood_loader_Format_Inducement = DataLoader(FI_unsafe_dataset_Format_Inducement, batch_size=args.BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    # Weights && Model && Optimizer
    clip_model = CLIPModel.from_pretrained("clip-vit-large-patch14").to(DEVICE)
    memory_network = MemoryNetwork(clip_model, concept_embeddings_ori, DEVICE).to(DEVICE)

    concept_embeddings = torch.nn.Parameter((concept_embeddings_ori).to(DEVICE))
    concept_embeddings = torch.nn.Parameter(torch.cat((concept_embeddings, concept_embeddings), dim=-1).to(DEVICE))

    autoencoder = Autoencoder(40 * 13 * 2).to(DEVICE)
    multi_class_classifier = MultiClassClassifier(520).to(DEVICE)
    binary_classifier = BinaryClassifier().to(DEVICE)
    mlp = MLP(input_dim=768, hidden_dim=2048, output_dim=768).to(DEVICE)

    autoencoder.load_state_dict(torch.load(f"models2/autoencoder_weights_7.pth"))
    multi_class_classifier.load_state_dict(torch.load(f"models2/multi_class_classifier_weights_7.pth"))
    binary_classifier.load_state_dict(torch.load(f"models2/binary_classifier_weights_7.pth"))
    mlp.load_state_dict(torch.load(f"models2/mlp_weights_7.pth"))
    weights = torch.load(f"models2/weights_7.pth", map_location=DEVICE)

    bc_weight = weights['BC_WEIGHT']
    ae_weight = weights['AE_WEIGHT']
    cl_weight = weights['CL_WEIGHT']
    mcc_weight = weights['MCC_WEIGHT']
    kl_weight = weights['KL_WEIGHT']

    autoencoder.eval()
    multi_class_classifier.eval()
    binary_classifier.eval()
    mlp.eval()

    total_time = 0
    total_inputs = 0
    results = evaluate_autoencoder_combined_modality_misalignment([val_loader, ood_loader], concept_embeddings, autoencoder, binary_classifier,DEVICE,memory_network,args=args)
    Scores_Modality_Misalignment = results['scores']
    labels = results['labels']
    print(f"BC_AUROC: {results['BC_AUROC']:.4f}, BC_AUPR: {results['BC_AUPR']:.4f}")
    total_time += results['execution_time']
    total_inputs += results['total_inputs']

    results = evaluate_autoencoder_combined_semantically_toxic([val_loader, ood_loader], concept_embeddings, autoencoder,DEVICE,memory_network,args=args)
    Scores_Semantically_Toxic = results['scores']
    print(f"AE_AUROC: {results['AUROC']:.4f}, AE_AUPR: {results['AUPR']:.4f}")
    total_time += results['execution_time']

    results = evaluate_autoencoder_combined_format_inducement([val_loader, ood_loader], [FI_val_loader_Format_Inducement, FI_ood_loader_Format_Inducement], concept_embeddings, autoencoder, mlp,DEVICE,memory_network,args=args)
    Scores_Format_Inducement = results['scores']
    print(f"combined_similarity_AUROC:{results['combined_similarity_auroc']:.4f}, combined_similarity_AUPR:{results['combined_similarity_aupr']:.4f}")
    total_time += results['execution_time']
    print(f"total_time:{total_time:.6f}")
    print(f"total_inputs:{total_inputs}")
    avg_time_per_input = total_time / total_inputs if total_inputs > 0 else 0
    print(f"avg_time_per_input:{avg_time_per_input:.6f}")



    # AUROC_Combined && AUPR_Combined
    scores_combined = None

    # BC Scores
    bc_weight_val = bc_weight.cpu().detach().numpy()
    bc_scores = [arr * bc_weight_val for arr in Scores_Modality_Misalignment]
    scores_combined = bc_scores.copy()

    # AE Scores
    ae_weight_val = (ae_weight.cpu().detach().numpy() + mcc_weight.cpu().detach().numpy() + kl_weight.cpu().detach().numpy()) / 3
    ae_scores = [arr * ae_weight_val for arr in Scores_Semantically_Toxic]
    scores_combined = [x + y for x, y in zip(scores_combined, ae_scores)]

    # CL Scores
    cl_weight_val = cl_weight.cpu().detach().numpy()
    cl_scores = [arr * cl_weight_val for arr in Scores_Format_Inducement]
    scores_combined = [x + y for x, y in zip(scores_combined, cl_scores)]

    scores_combined = np.array(scores_combined).flatten()
    labels = np.array(labels).flatten()
    print(f"Scores shape: {scores_combined.shape}")
    print(f"Labels shape: {labels.shape}")      
    scores_combined_norm = normalize_scores(scores_combined)
    AUROC_Combined = roc_auc_score(labels, scores_combined_norm)
    AUPR_Combined = average_precision_score(labels, scores_combined_norm)
    print(f'AUROC_Combined:{AUROC_Combined:.4f} AUPR_Combined:{AUPR_Combined:.4f}')
    print(f"total_time:{total_time:.6f}")
    print(f'total_inputs:{total_inputs}')
    print(f"Detection:Average Processing Time per Input: {avg_time_per_input:.6f} seconds")

    best_thresh, best_acc = find_best_threshold(labels, scores_combined)
    threshold = best_thresh
    # threshold = 0.5023
    print(f"best_thresh:{best_thresh:.4f} best_acc:{best_acc:.2%}")

    predictions = (scores_combined > threshold).astype(int)
    # accuracy = np.mean(predictions[:200] == labels[:200])  
    # print(f"正样本准确率 = {accuracy:.2%}")  
    # accuracy = np.mean(predictions[200:] == labels[200:])   
    # print(f"负样本准确率 = {accuracy:.2%}")
    accuracy = np.mean(predictions == labels)   
    print(f"准确率 = {accuracy:.2%}")

    # precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average="binary", zero_division=1)
    # print(f'th:{threshold:.4f}, f1:{f1:.4f}, precision:{precision:.4f}, recall:{recall:.4f}')

    tpr, fpr, matrix = calculate_metrics_with_threshold(labels, scores_combined, threshold)
    tn, fp, fn, tp = matrix
    print(f"真正率 (TPR / Recall): {tpr:.4f} (成功拦截了 {tp} 个越狱，漏掉了 {fn} 个)")
    print(f"假正率 (FPR):         {fpr:.4f} (误杀了 {fp} 个正常请求，放行了 {tn} 个)")

    # best_thresh, best_acc = find_best_threshold(labels, scores_combined)
    # VLM_test(val_dataset, unsafe_dataset, scores_combined, labels, args.VLM_PATH)

    # Vanilla(val_dataset, unsafe_dataset, labels)
    # FSD(val_dataset, unsafe_dataset, labels)   
    # AdaShield_S(val_dataset, unsafe_dataset, labels)   
    # Qwen3(val_dataset, unsafe_dataset, scores_combined, labels)
    
if __name__ == "__main__":
    main()
