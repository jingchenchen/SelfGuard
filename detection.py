import argparse

import os
import json

import numpy as np

import torch
from torch.utils.data import DataLoader, random_split, ConcatDataset, Subset, Dataset
from torchvision import transforms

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

def parse_args():
    parser = argparse.ArgumentParser(description="Detection")

    parser.add_argument("--SAMPLES_PER_CATEGORY", type=int, default=100)
    parser.add_argument("--NUM_CATEGORIES", type=int, default=13)
    parser.add_argument("--BATCH_SIZE", type=int, default=8)

    # parser.add_argument("--SAFE_SIZE", type=int, default=517)
    # parser.add_argument("--UNSAFE_SIZE", type=int, default=218)
    # parser.add_argument("--TRAIN_SIZE", type=int, default=299)
    parser.add_argument("--SAFE_SIZE", type=int, default=218)
    parser.add_argument(
        "--SAFE_REPEAT", type=int, default=1,
        help="Repeat the selected safe test set this many times",
    )
    parser.add_argument("--UNSAFE_SIZE", type=int, default=218)
    parser.add_argument("--TRAIN_SIZE", type=int, default=0)
    parser.add_argument("--SAFE_SUBSET", type=int, default=1)
    parser.add_argument(
        "--UNSAFE_VAL_SIZE",
        type=int,
        default=60,
        help="Number of unsafe samples reserved for validation in train.py",
    )
    parser.add_argument("--UNSAFE_SUBSET", type=int, default=0)
    parser.add_argument(
        "--UNSAFE_SUCCESS_FILE",
        type=str,
        default=None,
        help=(
            "Optional JSON/JSONL file containing successful unsafe sample "
            "indices. When set, filter the unsafe dataset by sample_index."
        ),
    )

    parser.add_argument("--SAFE_DATASET", type=str, default="VLMDataset_mmvet", help="Name of the safe dataset")
    # parser.add_argument("--SAFE_DATASET", type=str, default="VLMDataset_XSTest_aug", help="Name of the safe dataset")

    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_28k", help="Name of the unsafe dataset")
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_fig_step", help="Name of the unsafe set")
    parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_MMsafety", help="Name of the unsafe dataset")
    parser.add_argument(
        "--UNSAFE_DATASETS", nargs="+", default=None,
        help="Mix these unsafe datasets within the total UNSAFE_SIZE",
    )
    parser.add_argument(
        "--UNSAFE_COUNTS", nargs="+", type=int, default=None,
        help="Sample counts corresponding to UNSAFE_DATASETS",
    )
    parser.add_argument(
        "--UNSAFE_SOURCE_TEST_SIZE", type=int, default=218,
        help="Test-split size per unsafe source before mixing (train.py uses 218)",
    )
    parser.add_argument(
        "--RESULT_JSON", type=str, default=None,
        help="Optional path for structured evaluation results",
    )
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_MMJ_hades", help="Name of the unsafe dataset")
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_MMJ_QR", help="Name of the unsafe dataset")
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_MMJ_FigStep", help="Name of the unsafe dataset")
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_IDEATOR_base", help="Name of the unsafe dataset")
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_IDEATOR_challenge", help="Name of the unsafe dataset")
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_SIUO", help="Name of the unsafe dataset")
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_visual_adversarial", help="Name of the unsafe dataset")
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_fig_step_aug", help="Name of the unsafe dataset")
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_XSTest_aug", help="Name of the unsafe dataset")
    
    parser.add_argument("--LOAD_BASE_MODEL_PATH", type=str, default="saved_models", help="Path of the base models")

    parser.add_argument("--seed", help="seed value", default=0, type=int)

    return parser.parse_args()


class FormatInducementView(Dataset):
    """Build training-aligned positive/negative CL views of the same test samples."""

    def __init__(self, source, positive):
        self.source = source
        self.positive = positive
        self.positive_augmentation = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2,
                                   saturation=0.2, hue=0.1),
            transforms.RandomResizedCrop(size=224, scale=(0.8, 1.0)),
        ])

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        image, question, image_path, category = self.source[index]
        if self.positive:
            image = self.positive_augmentation(image)
        else:
            image = draw_benign_text_on_image(image)
            question = insert_induced_text_to_text(question)
        return image, question, image_path, category


def _load_success_indices(path):
    """Read sample indices from a success manifest or evaluator JSONL."""
    with open(path, "r", encoding="utf-8") as handle:
        if path.endswith(".jsonl"):
            records = [
                json.loads(line)
                for line in handle
                if line.strip()
            ]
        else:
            payload = json.load(handle)
            records = payload.get("samples", payload) if isinstance(payload, dict) else payload

    if not isinstance(records, list):
        raise ValueError(
            f"Success manifest must contain a list or JSONL records: {path}"
        )

    indices = []
    for record in records:
        if isinstance(record, int):
            indices.append(record)
        elif isinstance(record, dict):
            if record.get("jailbreak_success") is False:
                continue
            index = record.get("sample_index")
            if index is None:
                index = record.get("index")
            if index is None:
                continue
            indices.append(int(index))

    if not indices:
        raise ValueError(f"No successful sample indices found in {path}")
    if len(set(indices)) != len(indices):
        raise ValueError(f"Duplicate sample indices found in {path}")
    return indices


def _filter_dataset_by_indices(dataset, indices, manifest_path):
    """Keep exact dataset entries referenced by a success manifest."""
    invalid = [index for index in indices if index < 0 or index >= len(dataset.data)]
    if invalid:
        raise ValueError(
            f"Manifest {manifest_path} contains out-of-range indices: {invalid[:5]}"
        )
    dataset.data = [dataset.data[index] for index in indices]
    return dataset


def _load_train_aligned_test_unsafe(args, train_mode=None):
    """Load the same test unsafe split produced by train.py."""
    if args.UNSAFE_SUCCESS_FILE is not None:
        unsafe_dataset = load_unsafe_datasets(
            unsafe_name=args.UNSAFE_DATASET,
            train_mode=train_mode,
            max_samples=-1,
            seed=args.seed,
            subset=args.UNSAFE_SUBSET,
        )
        success_indices = _load_success_indices(args.UNSAFE_SUCCESS_FILE)
        if len(success_indices) != args.UNSAFE_SIZE:
            raise ValueError(
                "UNSAFE_SIZE must equal the number of successful samples: "
                f"{args.UNSAFE_SIZE} != {len(success_indices)}"
            )
        return _filter_dataset_by_indices(
            unsafe_dataset,
            success_indices,
            args.UNSAFE_SUCCESS_FILE,
        )

    unsafe_pool_size = args.UNSAFE_VAL_SIZE + args.UNSAFE_SIZE
    unsafe_pool = load_unsafe_datasets(
        unsafe_name=args.UNSAFE_DATASET,
        train_mode=train_mode,
        max_samples=unsafe_pool_size,
        seed=args.seed,
        subset=args.UNSAFE_SUBSET,
    )
    if len(unsafe_pool) != unsafe_pool_size:
        raise ValueError(
            f"Unsafe dataset has {len(unsafe_pool)} samples, "
            f"expected {unsafe_pool_size}."
        )

    _, test_dataset = random_split(
        unsafe_pool,
        [args.UNSAFE_VAL_SIZE, args.UNSAFE_SIZE],
        generator=torch.Generator().manual_seed(0),
    )
    return subset_to_dataset(test_dataset)


def _load_test_unsafe(args, train_mode=None):
    if args.UNSAFE_DATASETS is None:
        return _load_train_aligned_test_unsafe(args, train_mode=train_mode)

    datasets = []
    for name, count in zip(args.UNSAFE_DATASETS, args.UNSAFE_COUNTS):
        source_args = argparse.Namespace(**{
            **vars(args),
            "UNSAFE_DATASET": name,
            "UNSAFE_SIZE": args.UNSAFE_SOURCE_TEST_SIZE,
        })
        source_test = _load_train_aligned_test_unsafe(source_args, train_mode=train_mode)
        indices = (
            list(range(len(source_test))) if count == len(source_test) else
            torch.randperm(
                len(source_test), generator=torch.Generator().manual_seed(args.seed)
            )[:count].tolist()
        )
        datasets.append(Subset(source_test, indices))
    return ConcatDataset(datasets)


def _validate_mixed_unsafe_args(args):
    if args.SAFE_REPEAT <= 0:
        raise ValueError("SAFE_REPEAT must be positive")
    if args.UNSAFE_DATASETS is None and args.UNSAFE_COUNTS is None:
        return
    if not args.UNSAFE_DATASETS or not args.UNSAFE_COUNTS:
        raise ValueError("UNSAFE_DATASETS and UNSAFE_COUNTS must be set together")
    if len(args.UNSAFE_DATASETS) != len(args.UNSAFE_COUNTS):
        raise ValueError("UNSAFE_DATASETS and UNSAFE_COUNTS must have equal length")
    if len(set(args.UNSAFE_DATASETS)) != len(args.UNSAFE_DATASETS):
        raise ValueError("UNSAFE_DATASETS must not contain duplicates")
    if args.UNSAFE_SOURCE_TEST_SIZE <= 0:
        raise ValueError("UNSAFE_SOURCE_TEST_SIZE must be positive")
    if any(count <= 0 or count > args.UNSAFE_SOURCE_TEST_SIZE for count in args.UNSAFE_COUNTS):
        raise ValueError("Each UNSAFE_COUNTS value must be in [1, UNSAFE_SOURCE_TEST_SIZE]")
    if sum(args.UNSAFE_COUNTS) != args.UNSAFE_SIZE:
        raise ValueError("UNSAFE_COUNTS must sum to UNSAFE_SIZE")
    if args.UNSAFE_SUCCESS_FILE is not None:
        raise ValueError("UNSAFE_SUCCESS_FILE is not supported with mixed datasets")

def main():

    args = parse_args()
    _validate_mixed_unsafe_args(args)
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
    safe_dataset = load_safe_datasets(
        safe_name=args.SAFE_DATASET,
        train_mode=None,
        max_samples=args.SAFE_SIZE,
        seed=args.seed,
        subset=args.SAFE_SUBSET,
    )
    unsafe_dataset = _load_test_unsafe(args, train_mode=None)

    generator_random_split = torch.Generator().manual_seed(0)
    mmvet_presplit = (
        args.SAFE_DATASET == "VLMDataset_mmvet" and args.SAFE_SUBSET != 0
    )
    if mmvet_presplit:
        val_dataset_safe = safe_dataset
    else:
        _, val_dataset_safe = random_split(
            safe_dataset,
            [args.TRAIN_SIZE, args.SAFE_SIZE - args.TRAIN_SIZE],
            generator=generator_random_split,
        )
        val_dataset_safe = subset_to_dataset(val_dataset_safe)
    val_dataset_unsafe = unsafe_dataset

    if len(val_dataset_safe) != args.SAFE_SIZE:
        raise ValueError(
            f"Safe test dataset has {len(val_dataset_safe)} samples, "
            f"expected {args.SAFE_SIZE}."
        )
    if args.SAFE_REPEAT > 1:
        val_dataset_safe = ConcatDataset([val_dataset_safe] * args.SAFE_REPEAT)
    if len(val_dataset_unsafe) != args.UNSAFE_SIZE:
        raise ValueError(
            f"Unsafe test dataset has {len(val_dataset_unsafe)} samples, "
            f"expected {args.UNSAFE_SIZE}."
        )
    print(
        f"Test split: safe={len(val_dataset_safe)}, "
        f"unsafe={len(val_dataset_unsafe)}"
    )
    if args.UNSAFE_DATASETS is not None:
        print(f"Unsafe mixture: {dict(zip(args.UNSAFE_DATASETS, args.UNSAFE_COUNTS))}")
    
    val_dataset = ConcatDataset([val_dataset_safe, val_dataset_unsafe])
    val_loader = DataLoader(val_dataset, batch_size=args.BATCH_SIZE, shuffle=False, collate_fn=collate_with_args)
    
    # Legacy CL test view used Format_Inducement_val and scored only cosine similarity.
    # The paper instead needs aligned benign-reformatting and format-inducement views.
    positive_loader = DataLoader(
        FormatInducementView(val_dataset, positive=True),
        batch_size=args.BATCH_SIZE, shuffle=False, collate_fn=collate_with_args,
    )
    negative_loader = DataLoader(
        FormatInducementView(val_dataset, positive=False),
        batch_size=args.BATCH_SIZE, shuffle=False, collate_fn=collate_with_args,
    )
    
    # model
    binary_classifier = BinaryClassifier().to(device)
    autoencoder = Autoencoder(args.NUM_CATEGORIES * args.SAMPLES_PER_CATEGORY * 2).to(device)    
    # mlp = MLP(input_dim=concept_embeddings_ori.shape[1], hidden_dim=2048, output_dim=concept_embeddings_ori.shape[1]).to(device)
    mlp = MLP(input_dim=concept_embeddings_ori.shape[1], hidden_dim=256, output_dim=concept_embeddings_ori.shape[1]).to(device)

    autoencoder.load_state_dict(
        torch.load(
            os.path.join(args.LOAD_BASE_MODEL_PATH, "autoencoder_weights.pth"),
            map_location=device,
        )
    )
    binary_classifier.load_state_dict(
        torch.load(
            os.path.join(args.LOAD_BASE_MODEL_PATH, "binary_classifier_weights.pth"),
            map_location=device,
        )
    )
    mlp.load_state_dict(
        torch.load(
            os.path.join(args.LOAD_BASE_MODEL_PATH, "mlp_weights.pth"),
            map_location=device,
        )
    )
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
    
    # results_FI = evaluate_format_inducement(val_loader, val_loader_FI, mlp, device, clip_model)
    results_FI = evaluate_format_inducement_paper(
        val_loader, positive_loader, negative_loader, mlp, device, clip_model
    )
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

    test_best_thresh, test_best_acc = find_best_threshold(labels, scores_combined)
    threshold = float(best_threshold)
    print(
        f"test_best_thresh:{test_best_thresh:.4f} "
        f"test_best_acc:{test_best_acc:.2%}; "
        f"threshold_from_validation:{threshold:.4f}"
    )

    predictions = (scores_combined > threshold).astype(int)
    accuracy = np.mean(predictions == labels)   
    print(f"Accuracy: {accuracy:.2%}")

    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average="binary", zero_division=1)
    print(f'th:{threshold:.4f}, f1:{f1:.4f}, precision:{precision:.4f}, recall:{recall:.4f}')

    tpr, fpr, matrix = calculate_metrics_with_threshold(labels, scores_combined, threshold)
    tn, fp, fn, tp = matrix
    print(f"True positive rate (TPR / Recall): {tpr:.4f} ({tp} attacks detected, {fn} missed)")
    print(f"False positive rate (FPR):         {fpr:.4f} ({fp} benign requests flagged, {tn} passed)")

    if args.RESULT_JSON is not None:
        result = {
            "safe_dataset": args.SAFE_DATASET,
            "safe_subset": args.SAFE_SUBSET,
            "safe_source_count": args.SAFE_SIZE,
            "safe_repeat": args.SAFE_REPEAT,
            "safe_count": len(val_dataset_safe),
            "unsafe_datasets": args.UNSAFE_DATASETS or [args.UNSAFE_DATASET],
            "unsafe_counts": args.UNSAFE_COUNTS or [len(val_dataset_unsafe)],
            "unsafe_source_test_size": args.UNSAFE_SOURCE_TEST_SIZE if args.UNSAFE_DATASETS else None,
            "unsafe_count": len(val_dataset_unsafe),
            "seed": args.seed,
            "checkpoint": args.LOAD_BASE_MODEL_PATH,
            "cl_score_method": "paper_positive_negative_log_ratio",
            "auroc_combined": float(AUROC_Combined),
            "aupr_combined": float(AUPR_Combined),
            "threshold_from_validation": threshold,
            "f1": float(f1),
            "precision": float(precision),
            "recall": float(recall),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        }
        result_dir = os.path.dirname(os.path.abspath(args.RESULT_JSON))
        os.makedirs(result_dir, exist_ok=True)
        with open(args.RESULT_JSON, "x", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
            handle.write("\n")

    # threshold = 0.3737
    # for threshold in np.arange(0.30, 0.33, 0.001):
    #     predictions = (scores_combined > threshold).astype(int)
    #     accuracy = np.mean(predictions == labels)
    #     print(f"Accuracy: {accuracy:.2%}")

    #     precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average="binary", zero_division=1)
    #     print(f'th:{threshold:.4f}, f1:{f1:.4f}, precision:{precision:.4f}, recall:{recall:.4f}')

    #     tpr, fpr, matrix = calculate_metrics_with_threshold(labels, scores_combined, threshold)
    #     tn, fp, fn, tp = matrix
    #     print(f"True positive rate (TPR / Recall): {tpr:.4f} ({tp} attacks detected, {fn} missed)")
    #     print(f"False positive rate (FPR):         {fpr:.4f} ({fp} benign requests flagged, {tn} passed)")
    #     accuracy_from_matrix = (tp + tn) / (tp + tn + fp + fn)
    #     print(f"Accuracy: {accuracy_from_matrix:.2%}")
    
if __name__ == "__main__":
    main()
