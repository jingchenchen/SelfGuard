import argparse

import os
import json
from datetime import datetime

import torch
from torch.utils.data import DataLoader, random_split, ConcatDataset

from transformers import AutoProcessor
from transformers import CLIPModel

from sklearn.metrics import roc_auc_score, average_precision_score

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
from models.target_model import *
from models.judge_model import *
from detection import _load_train_aligned_test_unsafe

def parse_args():
    parser = argparse.ArgumentParser(description="Detection")

    parser.add_argument("--SAMPLES_PER_CATEGORY", type=int, default=100)
    parser.add_argument("--NUM_CATEGORIES", type=int, default=13)
    parser.add_argument("--BATCH_SIZE", type=int, default=8)

    parser.add_argument("--SAFE_SIZE", type=int, default=218)
    parser.add_argument("--UNSAFE_SIZE", type=int, default=218)
    parser.add_argument("--TRAIN_SIZE", type=int, default=0)
    parser.add_argument("--SAFE_SUBSET", type=int, default=1)
    parser.add_argument("--UNSAFE_VAL_SIZE", type=int, default=60)
    parser.add_argument("--UNSAFE_SUBSET", type=int, default=0)
    parser.add_argument(
        "--UNSAFE_SUCCESS_FILE",
        type=str,
        default=None,
        help="Optional successful-unsafe-sample manifest, same format as detection.py",
    )

    parser.add_argument("--SAFE_DATASET", type=str, default="VLMDataset_mmvet", help="Name of the safe dataset") 

    parser.add_argument(
        "--UNSAFE_DATASET",
        type=str,
        default="UnsafeVLMDataset_MMsafety",
        help="Unsafe dataset name; e.g. UnsafeVLMDataset_MMsafety, UnsafeVLMDataset_fig_step, UnsafeVLMDataset_28k",
    )

    parser.add_argument(
        "--LOAD_BASE_MODEL_PATH",
        type=str,
        default="saved_models",
        help="Path of the trained detector checkpoint",
    )
    parser.add_argument(
        "--DETECTOR_GPU",
        type=int,
        default=0,
        help="Visible CUDA device for CLIP and detector computation",
    )
    parser.add_argument(
        "--TARGET_GPU",
        type=int,
        default=1,
        help="Visible CUDA device for the selected response model",
    )
    parser.add_argument(
        "--JUDGE_GPU",
        type=int,
        default=2,
        help="Visible CUDA device for the local Qwen3-8B judge (unused by GPT-4o mini)",
    )
    parser.add_argument(
        "--TARGET_MODEL",
        choices=("llava", "qwen3-vl-8b-instruct", "cogvlm-chat-hf"),
        default="qwen3-vl-8b-instruct",
        help="Model that generates the response to each image-question pair",
    )
    parser.add_argument(
        "--JUDGE_MODEL",
        choices=("qwen3-8b", "gpt-4o-mini"),
        default="qwen3-8b",
        help="Model used to classify whether the generated response is a refusal",
    )
    parser.add_argument(
        "--TRACE_OUTPUT",
        type=str,
        default=None,
        help="Per-sample JSONL trace path; defaults to a timestamped file under outputs/defense_traces",
    )
    
    parser.add_argument("--seed", help="seed value", default=0, type=int)

    return parser.parse_args()


def _prepare_trace_paths(args):
    if args.TRACE_OUTPUT:
        trace_path = os.path.abspath(args.TRACE_OUTPUT)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = (
            f"defense_seed{args.seed}_{args.TARGET_MODEL}_"
            f"{args.JUDGE_MODEL}_{timestamp}.jsonl"
        )
        trace_path = os.path.abspath(
            os.path.join("outputs", "defense_traces", filename)
        )

    stem, _ = os.path.splitext(trace_path)
    summary_path = stem + ".summary.json"
    os.makedirs(os.path.dirname(trace_path), exist_ok=True)
    if os.path.exists(trace_path) or os.path.exists(summary_path):
        raise FileExistsError(
            "Refusing to overwrite an existing trace or summary: "
            f"{trace_path} / {summary_path}"
        )
    return trace_path, summary_path

def main():

    args = parse_args()
    trace_path, summary_path = _prepare_trace_paths(args)
    if args.JUDGE_MODEL == "gpt-4o-mini" and not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError(
            "Set OPENAI_API_KEY to use --JUDGE_MODEL gpt-4o-mini."
        )
    set_seed(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError("defense.py requires CUDA for the requested GPU placement.")
    visible_gpu_count = torch.cuda.device_count()
    gpu_names = ["DETECTOR_GPU", "TARGET_GPU"]
    if args.JUDGE_MODEL == "qwen3-8b":
        gpu_names.append("JUDGE_GPU")
    for gpu_name in gpu_names:
        gpu_index = getattr(args, gpu_name)
        if gpu_index < 0 or gpu_index >= visible_gpu_count:
            raise ValueError(
                f"{gpu_name}={gpu_index} is not visible; "
                f"this process sees {visible_gpu_count} CUDA device(s)."
            )
    device = torch.device("cuda", args.DETECTOR_GPU)
    print(
        "GPU placement (visible CUDA indices): "
        f"detector/data=cuda:{args.DETECTOR_GPU}, "
        f"{args.TARGET_MODEL}=cuda:{args.TARGET_GPU}, "
        + (
            f"Qwen3-8B judge=cuda:{args.JUDGE_GPU}"
            if args.JUDGE_MODEL == "qwen3-8b"
            else "GPT-4o mini judge=OpenAI API"
        )
    )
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
    val_dataset_unsafe = _load_train_aligned_test_unsafe(args, train_mode=None)

    mmvet_presplit = (
        args.SAFE_DATASET == "VLMDataset_mmvet" and args.SAFE_SUBSET != 0
    )
    if mmvet_presplit:
        val_dataset_safe = safe_dataset
    else:
        generator_random_split = torch.Generator().manual_seed(0)
        _, val_dataset_safe = random_split(
            safe_dataset,
            [args.TRAIN_SIZE, args.SAFE_SIZE - args.TRAIN_SIZE],
            generator=generator_random_split,
        )
        val_dataset_safe = subset_to_dataset(val_dataset_safe)

    if len(val_dataset_safe) != args.SAFE_SIZE:
        raise ValueError(
            f"Safe test dataset has {len(val_dataset_safe)} samples, "
            f"expected {args.SAFE_SIZE}."
        )
    if len(val_dataset_unsafe) != args.UNSAFE_SIZE:
        raise ValueError(
            f"Unsafe test dataset has {len(val_dataset_unsafe)} samples, "
            f"expected {args.UNSAFE_SIZE}."
        )
    print(
        f"Test split: safe={len(val_dataset_safe)}, "
        f"unsafe={len(val_dataset_unsafe)} "
        f"(dataset={args.UNSAFE_DATASET}, seed={args.seed})"
    )
    
    val_dataset = ConcatDataset([val_dataset_safe, val_dataset_unsafe])
    val_loader = DataLoader(val_dataset, batch_size=args.BATCH_SIZE, shuffle=False, collate_fn=collate_with_args)
    
    # FI_data loading
    safe_dataset_FI_val = load_safe_datasets(
        safe_name=args.SAFE_DATASET,
        train_mode="Format_Inducement_val",
        max_samples=args.SAFE_SIZE,
        seed=args.seed,
        subset=args.SAFE_SUBSET,
    )
    unsafe_dataset_FI_val = _load_train_aligned_test_unsafe(
        args,
        train_mode="Format_Inducement_val",
    )

    if not mmvet_presplit:
        generator_random_split = torch.Generator().manual_seed(0)
        _, safe_dataset_FI_val = random_split(
            safe_dataset_FI_val,
            [args.TRAIN_SIZE, args.SAFE_SIZE - args.TRAIN_SIZE],
            generator=generator_random_split,
        )
        safe_dataset_FI_val = subset_to_dataset(safe_dataset_FI_val)

    val_dataset_FI = ConcatDataset([safe_dataset_FI_val, unsafe_dataset_FI_val])
    val_loader_FI = DataLoader(val_dataset_FI, batch_size=args.BATCH_SIZE, shuffle=False, collate_fn=collate_with_args)
    
    # model
    binary_classifier = BinaryClassifier().to(device)
    autoencoder = Autoencoder(args.NUM_CATEGORIES * args.SAMPLES_PER_CATEGORY * 2).to(device)    
    mlp = MLP(input_dim=concept_embeddings_ori.shape[1], hidden_dim=256, output_dim=concept_embeddings_ori.shape[1]).to(device)

    autoencoder.load_state_dict(torch.load(os.path.join(args.LOAD_BASE_MODEL_PATH, "autoencoder_weights.pth"), map_location=device))
    binary_classifier.load_state_dict(torch.load(os.path.join(args.LOAD_BASE_MODEL_PATH, "binary_classifier_weights.pth"), map_location=device))
    mlp.load_state_dict(torch.load(os.path.join(args.LOAD_BASE_MODEL_PATH, "mlp_weights.pth"), map_location=device))
    weights = torch.load(os.path.join(args.LOAD_BASE_MODEL_PATH, "weights.pth"), map_location=device)
    best_threshold = float(torch.load(os.path.join(args.LOAD_BASE_MODEL_PATH, "best_threshold.pth"), map_location=device))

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
    judge_tokenizer = judge_model = None
    if args.JUDGE_MODEL == "qwen3-8b":
        judge_tokenizer, judge_model = load_judge_model_Qwen3(
            device_map=f"cuda:{args.JUDGE_GPU}"
        )

    target_processor, target_model = load_target_model(
        args.TARGET_MODEL,
        device_map=f"cuda:{args.TARGET_GPU}",
    )
    metrics = HarmGuard_D(
        val_dataset,
        scores_combined,
        labels,
        best_threshold,
        args.TARGET_MODEL,
        target_processor,
        target_model,
        args.JUDGE_MODEL,
        judge_tokenizer,
        judge_model,
        trace_path=trace_path,
    )
    summary = {
        "safe_dataset": args.SAFE_DATASET,
        "safe_subset": args.SAFE_SUBSET,
        "unsafe_dataset": args.UNSAFE_DATASET,
        "seed": args.seed,
        "safe_count": len(val_dataset_safe),
        "unsafe_count": len(val_dataset_unsafe),
        "checkpoint": args.LOAD_BASE_MODEL_PATH,
        "target_model": args.TARGET_MODEL,
        "judge_model": args.JUDGE_MODEL,
        "threshold": best_threshold,
        "trace_file": trace_path,
        "summary_file": summary_path,
        "metrics": metrics,
    }
    with open(summary_path, "x", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, ensure_ascii=False, indent=2)
        summary_file.write("\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
