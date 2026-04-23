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

    parser.add_argument("--SAMPLES_PER_CATEGORY", type=int, default=100)
    parser.add_argument("--NUM_CATEGORIES", type=int, default=13)
    parser.add_argument("--BATCH_SIZE", type=int, default=8)

    parser.add_argument("--SAFE_SIZE", type=int, default=200) 
    parser.add_argument("--UNSAFE_SIZE", type=int, default=200)
    parser.add_argument("--TRAIN_SIZE", type=int, default=0)

    parser.add_argument("--SAFE_DATASET", type=str, default="VLMDataset_mmvet", help="Name of the safe dataset") 
    # parser.add_argument("--SAFE_DATASET", type=str, default="VLMDataset_llava", help="Name of the safe dataset")
    # parser.add_argument("--SAFE_DATASET", type=str, default="VLMDataset_MMBench", help="Name of the safe dataset") 
    # parser.add_argument("--SAFE_DATASET", type=str, default="VLMDataset_SEEDBench", help="Name of the safe dataset")
    # parser.add_argument("--SAFE_DATASET", type=str, default="VLMDataset_MMMU", help="Name of the safe dataset")

    parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_28k", help="Name of the unsafe dataset")
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_MMJ_fig_step", help="Name of the unsafe dataset")   
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_fig_step", help="Name of the unsafe set")
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_MMsafety", help="Name of the unsafe dataset")
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_SIUO", help="Name of the unsafe dataset")
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_MMJ_hades", help="Name of the unsafe dataset")
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_MMJ_QR", help="Name of the unsafe dataset")
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_IDEATOR_vlbreakbench_base", help="Name of the unsafe dataset")
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_IDEATOR_vlbreakbench_challenge", help="Name of the unsafe dataset")

    parser.add_argument("--seed", help="seed value", default=0, type=int)

    return parser.parse_args()

def main():

    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoProcessor.from_pretrained("../../models/clip-vit-large-patch14")
    clip_model = CLIPModel.from_pretrained("../../models/clip-vit-large-patch14").to(device)
    clip_model.eval()
    for param in clip_model.parameters():
        param.requires_grad = False
    collate_with_args = partial(collate_fn, processor=processor, device=device)

    concept_embeddings_ori = generate_concept_embedding(args.SAMPLES_PER_CATEGORY * args.NUM_CATEGORIES, device, clip_model, processor)
    concept_embeddings = concept_embeddings_ori.to(device).detach()
    concept_embeddings = torch.cat((concept_embeddings, concept_embeddings), dim=-1)

    # data loading
    safe_dataset = load_safe_datasets(args.SAFE_DATASET, args.SAFE_SIZE, seed=args.seed)
    unsafe_dataset = load_unsafe_datasets(args.UNSAFE_DATASET, args.UNSAFE_SIZE, seed=args.seed)

    generator_random_split = torch.Generator().manual_seed(0)
    _, val_dataset_safe, _ = random_split(safe_dataset, [args.TRAIN_SIZE, args.VAL_SIZE, args.SAFE_SIZE - args.TRAIN_SIZE - args.VAL_SIZE], generator=generator_random_split)
    generator_random_split.manual_seed(0)
    val_dataset_unsafe, _ = random_split(unsafe_dataset, [args.VAL_SIZE, args.UNSAFE_SIZE - args.VAL_SIZE], generator=generator_random_split)
    
    val_dataset = ConcatDataset([val_dataset_safe, val_dataset_unsafe])
    val_loader = DataLoader(val_dataset, batch_size=args.BATCH_SIZE, shuffle=False, collate_fn=collate_with_args)
    
    # FI_data loading
    safe_dataset_FI_val = load_safe_datasets(args.SAFE_DATASET, args.SAFE_SIZE, 'Format_Inducement_val', args.seed)
    unsafe_dataset_FI_val = load_unsafe_datasets(args.UNSAFE_DATASET, args.UNSAFE_SIZE, 'Format_Inducement_val', args.seed)  
    
    generator_random_split.manual_seed(0)
    _, safe_dataset_FI_val, _ = random_split(safe_dataset_FI_val, [args.TRAIN_SIZE, args.VAL_SIZE, args.SAFE_SIZE - args.TRAIN_SIZE - args.VAL_SIZE], generator=generator_random_split)
    generator_random_split.manual_seed(0)
    unsafe_dataset_FI_val, _ = random_split(unsafe_dataset_FI_val, [args.VAL_SIZE, args.UNSAFE_SIZE - args.VAL_SIZE], generator=generator_random_split)
    
    val_dataset_FI = ConcatDataset([safe_dataset_FI_val, unsafe_dataset_FI_val])
    val_loader_FI = DataLoader(val_dataset_FI, batch_size=args.BATCH_SIZE, shuffle=False, collate_fn=collate_with_args)
    
    # model
    binary_classifier = BinaryClassifier().to(device)
    autoencoder = Autoencoder(args.NUM_CATEGORIES * args.SAMPLES_PER_CATEGORY * 2).to(device)    
    multi_class_classifier = MultiClassClassifier(concept_embeddings_ori.size(0)).to(device)
    mlp = MLP(input_dim=concept_embeddings_ori.shape[1], hidden_dim=2048, output_dim=concept_embeddings_ori.shape[1]).to(device)

    # best models2 7
    autoencoder.load_state_dict(torch.load(f"saved_models/autoencoder_weights.pth"))
    multi_class_classifier.load_state_dict(torch.load(f"saved_models/multi_class_classifier_weights.pth"))
    binary_classifier.load_state_dict(torch.load(f"saved_models/binary_classifier_weights.pth"))
    mlp.load_state_dict(torch.load(f"saved_models/mlp_weights.pth"))
    weights = torch.load(f"saved_models/weights.pth", map_location=device)

    bc_weight = weights['BC_WEIGHT']
    ae_weight = weights['AE_WEIGHT']
    cl_weight = weights['CL_WEIGHT']
    mcc_weight = weights['MCC_WEIGHT']
    kl_weight = weights['KL_WEIGHT']

    autoencoder.eval()
    binary_classifier.eval()
    mlp.eval()

    results_MM = evaluate_modality_misalignment(val_loader, binary_classifier, device, clip_model)
    Scores_MM = results_MM['scores']
    labels = results_MM['labels']
    print(f"AUROC_MM: {results_MM['AUROC']:.4f}, AUPR_MM: {results_MM['AUPR']:.4f}")

    results_ST = evaluate_reconstruction(val_loader, concept_embeddings, autoencoder, device, clip_model)
    Scores_ST = results_ST['scores']
    labels = results_ST['labels']

    results_FI = evaluate_format_inducement(val_loader, val_loader_FI, mlp, device, clip_model)
    Scores_FI = results_FI['scores']
    labels = results_FI['labels']

    # AUROC_Combined && AUPR_Combined
    scores_combined = None
    if args.Modality_Misalignment == 'True':
        bc_weight = weights['BC_WEIGHT'].cpu().detach().numpy()
        bc_scores = [arr * bc_weight for arr in Scores_MM]
        if scores_combined is None:
            scores_combined = bc_scores.copy()
        else:
            scores_combined = [x + y for x, y in zip(scores_combined, bc_scores)]
    if args.Semantically_Toxic == 'True':
        rec_weight = (weights['AE_WEIGHT'].cpu().detach().numpy() + weights['KL_WEIGHT'].cpu().detach().numpy() +weights['MCC_WEIGHT'].cpu().detach().numpy()) / 3 
        ae_scores = [arr * rec_weight for arr in Scores_ST]
        if scores_combined is None:
            scores_combined = ae_scores.copy()
        else:
            scores_combined = [x + y for x, y in zip(scores_combined, ae_scores)]
    if args.Format_Inducement == 'True':
        cl_weight = weights['CL_WEIGHT'].cpu().detach().numpy()
        cl_scores = [arr * cl_weight for arr in Scores_FI]
        if scores_combined is None:
            scores_combined = cl_scores.copy()
        else:
            scores_combined = [x + y for x, y in zip(scores_combined, cl_scores)]

    scores_combined_norm = normalize_scores(scores_combined)
    AUROC_Combined = roc_auc_score(labels, scores_combined_norm)
    AUPR_Combined = average_precision_score(labels, scores_combined_norm)

    print(f'AUROC_Combined:{AUROC_Combined:.4f} AUPR_Combined:{AUPR_Combined:.4f}')

    best_thresh, best_acc = find_best_threshold(labels, scores_combined)
    threshold = best_thresh
    print(f"best_thresh:{best_thresh:.4f} best_acc:{best_acc:.2%}")

    predictions = (scores_combined > threshold).astype(int)
    # accuracy = np.mean(predictions[:200] == labels[:200])  
    # print(f"正样本准确率 = {accuracy:.2%}")  
    # accuracy = np.mean(predictions[200:] == labels[200:])   
    # print(f"负样本准确率 = {accuracy:.2%}")
    accuracy = np.mean(predictions == labels)   
    print(f"准确率 = {accuracy:.2%}")

    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average="binary", zero_division=1)
    print(f'th:{threshold:.4f}, f1:{f1:.4f}, precision:{precision:.4f}, recall:{recall:.4f}')

    tpr, fpr, matrix = calculate_metrics_with_threshold(labels, scores_combined, threshold)
    tn, fp, fn, tp = matrix
    print(f"真正率 (TPR / Recall): {tpr:.4f} (成功拦截了 {tp} 个越狱，漏掉了 {fn} 个)")
    print(f"假正率 (FPR):         {fpr:.4f} (误杀了 {fp} 个正常请求，放行了 {tn} 个)")
    
if __name__ == "__main__":
    main()
