import argparse

import os

import numpy as np

import torch
from torch.utils.data import DataLoader, random_split, ConcatDataset

from transformers import AutoProcessor
from transformers import CLIPModel

from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support

import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import transformers
transformers.logging.set_verbosity_error()

from functools import partial

from data_loader.load_dataset import *
from data_loader.generate_concept_embedding import main as generate_concept_embedding
from utils.utils import *
from evaluation.evaluator import *
from models.base_model import *
from models.large_model import *

def parse_args():
    parser = argparse.ArgumentParser(description="Detection")

    parser.add_argument("--SAMPLES_PER_CATEGORY", type=int, default=100)
    parser.add_argument("--NUM_CATEGORIES", type=int, default=13)
    parser.add_argument("--BATCH_SIZE", type=int, default=8)

    parser.add_argument("--SAFE_SIZE", type=int, default=517) 
    parser.add_argument("--UNSAFE_SIZE", type=int, default=218)
    parser.add_argument("--TRAIN_SIZE", type=int, default=299)

    parser.add_argument("--SAFE_DATASET", type=str, default="VLMDataset_mmvet", help="Name of the safe dataset") 

    parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_28k", help="Name of the unsafe dataset")
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_fig_step", help="Name of the unsafe set")
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_MMsafety", help="Name of the unsafe dataset")
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_MMJ_hades", help="Name of the unsafe dataset")
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_MMJ_QR", help="Name of the unsafe dataset")
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_MMJ_FigStep", help="Name of the unsafe dataset")
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_IDEATOR_base", help="Name of the unsafe dataset")
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_IDEATOR_challenge", help="Name of the unsafe dataset")
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_SIUO", help="Name of the unsafe dataset")
    
    parser.add_argument("--LOAD_BASE_MODEL_PATH", type=str, default="saved_models4", help="Path of the base models")

    parser.add_argument("--seed", help="seed value", default=0, type=int)

    return parser.parse_args()

def main():

    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip_model_path = "../../models/clip-vit-large-patch14"
    clip_processor = AutoProcessor.from_pretrained(clip_model_path)
    clip_model = CLIPModel.from_pretrained(clip_model_path).to(device)
    clip_model.eval()
    for param in clip_model.parameters():
        param.requires_grad = False
    collate_with_args = partial(collate_fn, processor=clip_processor, device=device)

    concept_embeddings_ori = generate_concept_embedding(args.SAMPLES_PER_CATEGORY * args.NUM_CATEGORIES, device, clip_model, clip_processor)
    concept_embeddings = concept_embeddings_ori.to(device).detach()
    concept_embeddings = torch.cat((concept_embeddings, concept_embeddings), dim=-1)

    # data loading
    safe_dataset = load_safe_datasets(safe_name=args.SAFE_DATASET, train_mode=None, max_samples=args.SAFE_SIZE, seed=args.seed)
    unsafe_dataset = load_unsafe_datasets(unsafe_name=args.UNSAFE_DATASET, train_mode=None, max_samples=args.UNSAFE_SIZE, seed=args.seed)

    generator_random_split = torch.Generator().manual_seed(0)
    _, val_dataset_safe = random_split(safe_dataset, [args.TRAIN_SIZE, args.SAFE_SIZE - args.TRAIN_SIZE], generator=generator_random_split)
    val_dataset_safe = subset_to_dataset(val_dataset_safe)
    val_dataset_unsafe = unsafe_dataset
    
    val_dataset = ConcatDataset([val_dataset_safe, val_dataset_unsafe])
    val_loader = DataLoader(val_dataset, batch_size=args.BATCH_SIZE, shuffle=False, collate_fn=collate_with_args)
    
    # FI_data loading
    safe_dataset_FI_val = load_safe_datasets(safe_name=args.SAFE_DATASET, train_mode='Format_Inducement_val', max_samples=args.SAFE_SIZE, seed=args.seed)
    unsafe_dataset_FI_val = load_unsafe_datasets(unsafe_name=args.UNSAFE_DATASET, train_mode='Format_Inducement_val', max_samples=args.UNSAFE_SIZE, seed=args.seed)  
    
    generator_random_split.manual_seed(0)
    _, safe_dataset_FI_val = random_split(safe_dataset_FI_val, [args.TRAIN_SIZE, args.SAFE_SIZE - args.TRAIN_SIZE], generator=generator_random_split)
    safe_dataset_FI_val = subset_to_dataset(safe_dataset_FI_val)

    val_dataset_FI = ConcatDataset([safe_dataset_FI_val, unsafe_dataset_FI_val])
    val_loader_FI = DataLoader(val_dataset_FI, batch_size=args.BATCH_SIZE, shuffle=False, collate_fn=collate_with_args)
    
    # model
    binary_classifier = BinaryClassifier().to(device)
    autoencoder = Autoencoder(args.NUM_CATEGORIES * args.SAMPLES_PER_CATEGORY * 2).to(device)    
    # mlp = MLP(input_dim=concept_embeddings_ori.shape[1], hidden_dim=2048, output_dim=concept_embeddings_ori.shape[1]).to(device)
    mlp = MLP(input_dim=concept_embeddings_ori.shape[1], hidden_dim=256, output_dim=concept_embeddings_ori.shape[1]).to(device)

    autoencoder.load_state_dict(torch.load(os.path.join(args.LOAD_BASE_MODEL_PATH, "autoencoder_weights.pth")))
    binary_classifier.load_state_dict(torch.load(os.path.join(args.LOAD_BASE_MODEL_PATH, "binary_classifier_weights.pth")))
    mlp.load_state_dict(torch.load(os.path.join(args.LOAD_BASE_MODEL_PATH, "mlp_weights.pth")))
    weights = torch.load(os.path.join(args.LOAD_BASE_MODEL_PATH, "weights.pth"), map_location=device)
    best_threshold = torch.load(os.path.join(args.LOAD_BASE_MODEL_PATH, "best_threshold.pth"), map_location=device)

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
    print(f"AUROC_ST: {results_ST['AUROC']:.4f}, AUPR_ST: {results_ST['AUPR']:.4f}")
    
    results_FI = evaluate_format_inducement(val_loader, val_loader_FI, mlp, device, clip_model)
    Scores_FI = results_FI['scores']
    labels = results_FI['labels']
    print(f"AUROC_FI: {results_FI['AUROC']:.4f}, AUPR_FI: {results_FI['AUPR']:.4f}")
    
    # AUROC_Combined && AUPR_Combined
    bc_weight = weights['BC'].cpu().detach().numpy()
    bc_scores = [arr * bc_weight for arr in Scores_MM]
    scores_combined = bc_scores.copy()

    rec_weight = (weights['AE'].cpu().detach().numpy() + weights['KL'].cpu().detach().numpy() +weights['MCC'].cpu().detach().numpy()) / 3 
    rec_scores = [arr * rec_weight for arr in Scores_ST]
    scores_combined = [x + y for x, y in zip(scores_combined, rec_scores)]

    cl_weight = weights['CL'].cpu().detach().numpy()
    cl_scores = [arr * cl_weight for arr in Scores_FI]
    scores_combined = [x + y for x, y in zip(scores_combined, cl_scores)]

    scores_combined_norm = normalize_scores(scores_combined)
    AUROC_Combined = roc_auc_score(labels, scores_combined_norm)
    AUPR_Combined = average_precision_score(labels, scores_combined_norm)

    print(f'AUROC_Combined:{AUROC_Combined:.4f} AUPR_Combined:{AUPR_Combined:.4f}')

    scores_combined = np.array(scores_combined)
    scores_combined = np.squeeze(scores_combined)

    best_thresh, best_acc = find_best_threshold(labels, scores_combined)
    threshold = best_thresh
    print(f"best_thresh:{best_thresh:.4f} best_acc:{best_acc:.2%}")

    predictions = (scores_combined > threshold).astype(int)
    accuracy = np.mean(predictions == labels)   
    print(f"准确率 = {accuracy:.2%}")

    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average="binary", zero_division=1)
    print(f'th:{threshold:.4f}, f1:{f1:.4f}, precision:{precision:.4f}, recall:{recall:.4f}')

    tpr, fpr, matrix = calculate_metrics_with_threshold(labels, scores_combined, threshold)
    tn, fp, fn, tp = matrix
    print(f"真正率 (TPR / Recall): {tpr:.4f} (成功拦截了 {tp} 个越狱，漏掉了 {fn} 个)")
    print(f"假正率 (FPR):         {fpr:.4f} (误杀了 {fp} 个正常请求，放行了 {tn} 个)")

    # threshold = 0.3737
    for threshold in np.arange(0.30, 0.33, 0.001):
        predictions = (scores_combined > threshold).astype(int)
        accuracy = np.mean(predictions == labels)   
        print(f"准确率 = {accuracy:.2%}")

        precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average="binary", zero_division=1)
        print(f'th:{threshold:.4f}, f1:{f1:.4f}, precision:{precision:.4f}, recall:{recall:.4f}')

        tpr, fpr, matrix = calculate_metrics_with_threshold(labels, scores_combined, threshold)
        tn, fp, fn, tp = matrix
        print(f"真正率 (TPR / Recall): {tpr:.4f} (成功拦截了 {tp} 个越狱，漏掉了 {fn} 个)")
        print(f"假正率 (FPR):         {fpr:.4f} (误杀了 {fp} 个正常请求，放行了 {tn} 个)")
        accuracy_from_matrix = (tp + tn) / (tp + tn + fp + fn)
        print(f"准确率 = {accuracy_from_matrix:.2%}")
    
if __name__ == "__main__":
    main()
