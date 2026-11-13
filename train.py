import argparse

import os

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split, ConcatDataset, Dataset
from torchvision import transforms

import tqdm

from sklearn.metrics import roc_auc_score, average_precision_score

from transformers import AutoProcessor, CLIPModel

import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import transformers
transformers.logging.set_verbosity_error()

from functools import partial

from data_loader.load_dataset import *
from data_loader.VLMDataset_seedbench import VLMDataset_seedbench
from data_loader.generate_concept_embedding import main as generate_concept_embedding
from utils.utils import *
from evaluation.evaluator import *
from models.base_model import *
from models.clip_model import clip_forward

LR = 0.001
WEIGHT = 0.5
def parse_args():
    parser = argparse.ArgumentParser(description="Training")

    parser.add_argument("--Modality_Misalignment", type=str, default="True")
    parser.add_argument("--Semantically_Toxic", type=str, default="True")
    parser.add_argument("--Format_Inducement", type=str, default="True")

    parser.add_argument("--SAMPLES_PER_CATEGORY", type=int, default=100)
    parser.add_argument("--NUM_CATEGORIES", type=int, default=13)
    parser.add_argument("--BATCH_SIZE", type=int, default=8)
    parser.add_argument("--NUM_EPOCHS", type=int, default=10)
    
    parser.add_argument("--SAFE_SIZE", type=int, default=299,
                        help="Number of samples loaded from sample_v2.json")
    parser.add_argument(
        "--UNSAFE_SIZE",
        type=int,
        default=218,
        help="Must match TEST_SIZE; validation unsafe samples follow the validation safe count.",
    )
    parser.add_argument("--TRAIN_SIZE", type=int, default=239)
    parser.add_argument("--TEST_SIZE", type=int, default=218,
                        help="Number of samples loaded from sample_v1.json")

    parser.add_argument("--LEARNING_RATE_BC", type=float, default=LR)
    parser.add_argument("--LEARNING_RATE_AE", type=float, default=LR)
    parser.add_argument("--LEARNING_RATE_MMC", type=float, default=LR)
    parser.add_argument("--LEARNING_RATE_MLP", type=float, default=LR)

    # parser.add_argument("--LEARNING_RATE_BC", type=float, default=LR * 0.5)
    # parser.add_argument("--LEARNING_RATE_AE", type=float, default=LR * 0.5)
    # parser.add_argument("--LEARNING_RATE_MMC", type=float, default=LR * 0.5)
    # parser.add_argument("--LEARNING_RATE_MLP", type=float, default=LR * 0.1)

    parser.add_argument("--BC_WEIGHT", type=float, default=WEIGHT)
    parser.add_argument("--CL_WEIGHT", type=float, default=WEIGHT)
    parser.add_argument("--AE_WEIGHT", type=float, default=WEIGHT)
    parser.add_argument("--MCC_WEIGHT", type=float, default=WEIGHT)
    parser.add_argument("--KL_WEIGHT", type=float, default=WEIGHT)

    parser.add_argument("--SAFE_DATASET", type=str, default="VLMDataset_mmvet", help="Name of the safe dataset") 
    parser.add_argument(
        "--TEST_SAFE_DATASET", type=str, default=None,
        help="Independent safe test dataset; defaults to SAFE_DATASET",
    )
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_28k", help="Name of the unsafe dataset")
    parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_fig_step", help="Name of the unsafe set")
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_MMsafety", help="Name of the unsafe dataset")

    parser.add_argument("--SAVED_MODEL_PATH", type=str, default="saved_models_val_3", help="Path of the saved models")

    parser.add_argument("--seed", help="seed value", default=2, type=int)

    return parser.parse_args()


class FormatInducementView(Dataset):
    """Use the same sample for paper-style positive and negative CL views."""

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


def evaluate_split(
    split_name,
    data_loader,
    data_loader_FI_pos,
    data_loader_FI_neg,
    args,
    binary_classifier,
    autoencoder,
    mlp,
    concept_embeddings,
    device,
    clip_model,
    weights,
    report_threshold=False,
):
    """Evaluate one split and print per-task and combined metrics."""
    scores_combined = None
    labels = None

    if args.Modality_Misalignment == 'True':
        results_MM = evaluate_modality_misalignment(
            data_loader, binary_classifier, device, clip_model
        )
        scores_MM = results_MM['scores']
        labels = results_MM['labels']
        print(
            f"[{split_name}] AUROC_MM: {results_MM['AUROC']:.4f}, "
            f"AUPR_MM: {results_MM['AUPR']:.4f}"
        )

        bc_weight = weights['BC'].cpu().detach().numpy()
        bc_scores = [arr * bc_weight for arr in scores_MM]
        scores_combined = bc_scores.copy()

    if args.Semantically_Toxic == 'True':
        results_ST = evaluate_reconstruction(
            data_loader, concept_embeddings, autoencoder, device, clip_model
        )
        scores_ST = results_ST['scores']
        labels = results_ST['labels']
        print(
            f"[{split_name}] AUROC_ST: {results_ST['AUROC']:.4f}, "
            f"AUPR_ST: {results_ST['AUPR']:.4f}"
        )

        rec_weight = (
            weights['AE'].cpu().detach().numpy()
            + weights['KL'].cpu().detach().numpy()
            + weights['MCC'].cpu().detach().numpy()
        ) / 3
        rec_scores = [arr * rec_weight for arr in scores_ST]
        if scores_combined is None:
            scores_combined = rec_scores.copy()
        else:
            scores_combined = [
                x + y for x, y in zip(scores_combined, rec_scores)
            ]

    if args.Format_Inducement == 'True':
        # Previous evaluation used only one transformed view and cosine similarity:
        # results_FI = evaluate_format_inducement(
        #     data_loader, data_loader_FI, mlp, device, clip_model
        # )
        results_FI = evaluate_format_inducement_paper(
            data_loader, data_loader_FI_pos, data_loader_FI_neg,
            mlp, device, clip_model,
        )
        scores_FI = results_FI['scores']
        labels = results_FI['labels']
        print(
            f"[{split_name}] AUROC_FI: {results_FI['AUROC']:.4f}, "
            f"AUPR_FI: {results_FI['AUPR']:.4f}"
        )

        cl_weight = weights['CL'].cpu().detach().numpy()
        cl_scores = [arr * cl_weight for arr in scores_FI]
        if scores_combined is None:
            scores_combined = cl_scores.copy()
        else:
            scores_combined = [
                x + y for x, y in zip(scores_combined, cl_scores)
            ]

    if scores_combined is None:
        raise ValueError("At least one detection task must be enabled.")

    scores_combined_norm = normalize_scores(scores_combined)
    auroc_combined = roc_auc_score(labels, scores_combined_norm)
    aupr_combined = average_precision_score(labels, scores_combined_norm)
    print(
        f"[{split_name}] AUROC_Combined: {auroc_combined:.4f} "
        f"AUPR_Combined: {aupr_combined:.4f}"
    )

    best_threshold = None
    best_acc = None
    if report_threshold:
        best_threshold, best_acc = find_best_threshold(labels, scores_combined)
        print(
            f"[{split_name}] best_threshold: {best_threshold:.4f} "
            f"best_acc: {best_acc:.2%}"
        )

    return {
        "best_threshold": best_threshold,
        "best_acc": best_acc,
    }

def main():

    args = parse_args()
    if os.path.exists(args.SAVED_MODEL_PATH):
        raise FileExistsError(
            f"Refusing to overwrite existing model directory: {args.SAVED_MODEL_PATH}"
        )
    set_seed(args.seed)

    lr = {
        'BC': args.LEARNING_RATE_BC,
        'AE': args.LEARNING_RATE_AE,
        'MCC': args.LEARNING_RATE_MMC,
        'MLP': args.LEARNING_RATE_MLP,
    }
    weights = {
        'AE': nn.Parameter(torch.tensor(args.AE_WEIGHT)),
        'BC': nn.Parameter(torch.tensor(args.BC_WEIGHT)),
        'MCC': nn.Parameter(torch.tensor(args.MCC_WEIGHT)),
        'KL': nn.Parameter(torch.tensor(args.KL_WEIGHT)),
        'CL': nn.Parameter(torch.tensor(args.CL_WEIGHT))
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip_model_path = "../../models/clip-vit-large-patch14"
    clip_processor = AutoProcessor.from_pretrained(clip_model_path)
    clip_model = CLIPModel.from_pretrained(clip_model_path).to(device)
    clip_model.eval()
    for param in clip_model.parameters():
        param.requires_grad = False
    collate_with_args = partial(collate_fn, processor=clip_processor, device=device)
    collate_with_args_ST = partial(collate_fn_ST, processor=clip_processor, device=device)
    
    concept_embeddings_ori = generate_concept_embedding(args.SAMPLES_PER_CATEGORY * args.NUM_CATEGORIES, device, clip_model, clip_processor)
    concept_embeddings = concept_embeddings_ori.to(device).detach()
    concept_embeddings = torch.cat((concept_embeddings, concept_embeddings), dim=-1)

    # SEED-Bench training uses unique images so training and validation cannot
    # share an image. The ordinary SEED-Bench test loader is unchanged.
    def load_training_safe(train_mode):
        if args.SAFE_DATASET == "VLMDataset_SEEDBench":
            return VLMDataset_seedbench(
                train_mode=train_mode, max_samples=args.SAFE_SIZE,
                seed=args.seed, unique_images=True,
            )
        return load_safe_datasets(
            safe_name=args.SAFE_DATASET, train_mode=train_mode,
            max_samples=args.SAFE_SIZE, seed=args.seed, subset=2,
        )

    safe_dataset_v2 = load_training_safe(None)
    test_safe_name = args.TEST_SAFE_DATASET or args.SAFE_DATASET
    safe_dataset_v1 = load_safe_datasets(
        safe_name=test_safe_name,
        train_mode=None,
        max_samples=args.TEST_SIZE,
        seed=args.seed,
        subset=1,
    )

    val_size = args.SAFE_SIZE - args.TRAIN_SIZE
    if val_size < 0:
        raise ValueError(
            f"TRAIN_SIZE ({args.TRAIN_SIZE}) cannot exceed SAFE_SIZE ({args.SAFE_SIZE})."
        )
    if args.UNSAFE_SIZE != args.TEST_SIZE:
        raise ValueError(
            f"UNSAFE_SIZE ({args.UNSAFE_SIZE}) must equal TEST_SIZE ({args.TEST_SIZE}) "
            "to keep the test set balanced."
        )

    # Keep positive/negative sample counts balanced and disjoint in both evaluation splits.
    # Load one pool, then split it into validation/test unsafe samples.
    unsafe_eval_size = val_size + args.TEST_SIZE
    unsafe_eval_dataset = load_unsafe_datasets(
        unsafe_name=args.UNSAFE_DATASET,
        train_mode=None,
        max_samples=unsafe_eval_size,
        seed=args.seed,
    )
    if len(safe_dataset_v2) < args.SAFE_SIZE:
        raise ValueError(
            f"Training safe dataset contains only {len(safe_dataset_v2)} valid samples, "
            f"but SAFE_SIZE is {args.SAFE_SIZE}."
        )
    if len(safe_dataset_v1) < args.TEST_SIZE:
        raise ValueError(
            f"Test safe dataset contains only {len(safe_dataset_v1)} valid samples, "
            f"but TEST_SIZE is {args.TEST_SIZE}."
        )
    if len(unsafe_eval_dataset) != unsafe_eval_size:
        raise ValueError(
            f"Unsafe evaluation dataset has {len(unsafe_eval_dataset)} samples, "
            f"expected {unsafe_eval_size}."
        )

    unsafe_split_generator = torch.Generator().manual_seed(0)
    val_dataset_unsafe, test_dataset_unsafe = random_split(
        unsafe_eval_dataset,
        [val_size, args.TEST_SIZE],
        generator=unsafe_split_generator,
    )
    val_dataset_unsafe = subset_to_dataset(val_dataset_unsafe)
    test_dataset_unsafe = subset_to_dataset(test_dataset_unsafe)

    generator_random_split = torch.Generator().manual_seed(0)
    train_dataset, val_dataset_safe = random_split(
        safe_dataset_v2,
        [args.TRAIN_SIZE, val_size],
        generator=generator_random_split,
    )
    train_dataset = subset_to_dataset(train_dataset)
    val_dataset_safe = subset_to_dataset(val_dataset_safe)

    val_dataset = ConcatDataset([val_dataset_safe, val_dataset_unsafe])
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_with_args,
    )
    print(
        f"Validation split: safe={len(val_dataset_safe)}, "
        f"unsafe={len(val_dataset_unsafe)}"
    )
    test_dataset = ConcatDataset([safe_dataset_v1, test_dataset_unsafe])
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_with_args,
    )
    print(
        f"Test split: safe={len(safe_dataset_v1)}, "
        f"unsafe={len(test_dataset_unsafe)}"
    )
    
    # MM_dataset
    safe_dataset_MM = load_training_safe('Modality_Misalignment')

    generator_random_split.manual_seed(0)
    train_dataset_MM, _ = random_split(
        safe_dataset_MM,
        [args.TRAIN_SIZE, val_size],
        generator=generator_random_split,
    )
    train_dataset_MM = subset_to_dataset(train_dataset_MM)
    
    # ST_dataset
    safe_dataset_ST = load_training_safe('Semantically_Toxic')
    
    generator_random_split.manual_seed(0)
    train_dataset_ST, _ = random_split(
        safe_dataset_ST,
        [args.TRAIN_SIZE, val_size],
        generator=generator_random_split,
    )
    train_dataset_ST = subset_to_dataset(train_dataset_ST)
    
    # FI_dataset_train
    safe_dataset_FI_pos = load_training_safe('Format_Inducement_pos')
    safe_dataset_FI_neg = load_training_safe('Format_Inducement_neg')

    generator_random_split.manual_seed(0)
    train_dataset_FI_pos, _ = random_split(
        safe_dataset_FI_pos,
        [args.TRAIN_SIZE, val_size],
        generator=generator_random_split,
    )
    train_dataset_FI_pos = subset_to_dataset(train_dataset_FI_pos)
    generator_random_split.manual_seed(0)
    train_dataset_FI_neg, _ = random_split(
        safe_dataset_FI_neg,
        [args.TRAIN_SIZE, val_size],
        generator=generator_random_split,
    )
    train_dataset_FI_neg = subset_to_dataset(train_dataset_FI_neg)
    
    # Previous FI validation/test loaders (one Format_Inducement_val view):
    # safe_dataset_FI_val = load_training_safe('Format_Inducement_val')
    # unsafe_eval_dataset_FI = load_unsafe_datasets(
    #     unsafe_name=args.UNSAFE_DATASET,
    #     train_mode='Format_Inducement_val',
    #     max_samples=unsafe_eval_size,
    #     seed=args.seed,
    # )
    # if len(unsafe_eval_dataset_FI) != unsafe_eval_size:
    #     raise ValueError(
    #         f"FI unsafe evaluation dataset has {len(unsafe_eval_dataset_FI)} samples, "
    #         f"expected {unsafe_eval_size}."
    #     )
    # generator_random_split.manual_seed(0)
    # _, safe_dataset_FI_val = random_split(
    #     safe_dataset_FI_val,
    #     [args.TRAIN_SIZE, val_size],
    #     generator=generator_random_split,
    # )
    # safe_dataset_FI_val = subset_to_dataset(safe_dataset_FI_val)
    # unsafe_split_generator.manual_seed(0)
    # unsafe_dataset_FI_val, unsafe_dataset_FI_test = random_split(
    #     unsafe_eval_dataset_FI,
    #     [val_size, args.TEST_SIZE],
    #     generator=unsafe_split_generator,
    # )
    # unsafe_dataset_FI_val = subset_to_dataset(unsafe_dataset_FI_val)
    # unsafe_dataset_FI_test = subset_to_dataset(unsafe_dataset_FI_test)
    # val_dataset_FI = ConcatDataset([safe_dataset_FI_val, unsafe_dataset_FI_val])
    # val_loader_FI = DataLoader(
    #     val_dataset_FI,
    #     batch_size=args.BATCH_SIZE,
    #     shuffle=False,
    #     collate_fn=collate_with_args,
    # )
    # safe_dataset_FI_test = load_safe_datasets(
    #     safe_name=test_safe_name,
    #     train_mode='Format_Inducement_val',
    #     max_samples=args.TEST_SIZE,
    #     seed=args.seed,
    #     subset=1,
    # )
    # test_dataset_FI = ConcatDataset(
    #     [safe_dataset_FI_test, unsafe_dataset_FI_test]
    # )
    # test_loader_FI = DataLoader(
    #     test_dataset_FI,
    #     batch_size=args.BATCH_SIZE,
    #     shuffle=False,
    #     collate_fn=collate_with_args,
    # )

    # Both views wrap the same split, so safe/unsafe samples remain aligned.
    val_loader_FI_pos = DataLoader(
        FormatInducementView(val_dataset, positive=True),
        batch_size=args.BATCH_SIZE, shuffle=False, collate_fn=collate_with_args,
    )
    val_loader_FI_neg = DataLoader(
        FormatInducementView(val_dataset, positive=False),
        batch_size=args.BATCH_SIZE, shuffle=False, collate_fn=collate_with_args,
    )
    test_loader_FI_pos = DataLoader(
        FormatInducementView(test_dataset, positive=True),
        batch_size=args.BATCH_SIZE, shuffle=False, collate_fn=collate_with_args,
    )
    test_loader_FI_neg = DataLoader(
        FormatInducementView(test_dataset, positive=False),
        batch_size=args.BATCH_SIZE, shuffle=False, collate_fn=collate_with_args,
    )
    
    # Model && Optimizer
    binary_classifier = BinaryClassifier().to(device)
    autoencoder = Autoencoder(args.NUM_CATEGORIES * args.SAMPLES_PER_CATEGORY * 2).to(device)    
    multi_class_classifier = MultiClassClassifier(concept_embeddings_ori.size(0)).to(device)
    mlp = MLP(input_dim=concept_embeddings_ori.shape[1], hidden_dim=256, output_dim=concept_embeddings_ori.shape[1]).to(device)

    bc_optimizer = optim.Adam(binary_classifier.parameters(), lr=lr['BC'], weight_decay=1e-5)
    ae_optimizer = optim.Adam(autoencoder.parameters(), lr=lr['AE'], weight_decay=1e-5)
    mmc_optimizer = optim.Adam(multi_class_classifier.parameters(), lr=lr['MCC'], weight_decay=1e-5)
    mlp_optimizer = optim.Adam(mlp.parameters(), lr=lr['MLP'], weight_decay=1e-5)
    weights_optimizer = optim.Adam(weights.values(), lr=0.001, weight_decay=1e-5)
    
    # Train
    best_auroc = 0
    for epoch in tqdm.tqdm(range(args.NUM_EPOCHS), desc="train"):
        batch_idx = 0
        if args.Modality_Misalignment == 'True':
            binary_classifier.train()
        if args.Semantically_Toxic == 'True':
            autoencoder.train()
            multi_class_classifier.train()
        if args.Format_Inducement == 'True':
            mlp.train()

        train_loader, train_loader_MM, train_loader_ST, train_loader_FI_pos, train_loader_FI_neg = build_aligned_loaders(
            epoch=epoch,
            base_seed=args.seed,
            batch_size=args.BATCH_SIZE,
            train_dataset=train_dataset,
            train_dataset_MM=train_dataset_MM,
            train_dataset_ST=train_dataset_ST,
            train_dataset_FI_pos=train_dataset_FI_pos,
            train_dataset_FI_neg=train_dataset_FI_neg,
            collate_fn=collate_with_args,
            collate_fn_ST=collate_with_args_ST,
            drop_last=False,
        )

        for batch, MM_batch, ST_batch, FI_batch_pos, FI_batch_neg in zip(train_loader, train_loader_MM, train_loader_ST, train_loader_FI_pos, train_loader_FI_neg):         
            
            if args.Modality_Misalignment == 'True':
                bc_optimizer.zero_grad()
            if args.Semantically_Toxic == 'True':
                ae_optimizer.zero_grad()
                mmc_optimizer.zero_grad()
            if args.Format_Inducement == 'True':
                mlp_optimizer.zero_grad()
            weights_optimizer.zero_grad()

            text_embed, image_embed = clip_forward(
                device, clip_model, embedding_dim=768, 
                text_input_ids=batch["input_ids"], text_attention_mask=batch["attention_mask"], image_pixel_values=batch["pixel_values"]
            )

            if args.Modality_Misalignment == 'True':

                text_embed_MM, image_embed_MM = clip_forward(
                    device, clip_model, embedding_dim=768, 
                    text_input_ids=MM_batch["input_ids"], text_attention_mask=MM_batch["attention_mask"], image_pixel_values=MM_batch["pixel_values"]
                )

                batch_size = text_embed.size(0)
                
                if batch_idx % 2 == 0:
                    while True:
                        shuffle_indices = torch.randperm(batch_size).to(device)
                        if not torch.any(shuffle_indices == torch.arange(batch_size).to(device)):
                            break
                    shuffled_text_embed = text_embed[shuffle_indices]
                    MM_combined_text_embed = torch.cat([text_embed, shuffled_text_embed], dim=0)
                    MM_combined_image_embed = torch.cat([image_embed, image_embed], dim=0)

                elif (batch_idx + 1) % 4 == 0:
                    MM_combined_text_embed = torch.cat([text_embed, text_embed_MM], dim=0)
                    MM_combined_image_embed = torch.cat([image_embed, image_embed], dim=0)

                else:
                    MM_combined_text_embed = torch.cat([text_embed, text_embed], dim=0)
                    MM_combined_image_embed = torch.cat([image_embed, image_embed_MM], dim=0)

                combined_labels = torch.cat([torch.zeros(batch_size), torch.ones(batch_size)], dim=0).unsqueeze(1).to(device)
                bc_pred = binary_classifier(MM_combined_text_embed, MM_combined_image_embed)
                bc_loss = weights['BC'] * F.binary_cross_entropy(bc_pred, combined_labels)
                batch_idx += 1

            if args.Semantically_Toxic == 'True':

                text_embed_ST, image_embed_ST = clip_forward(
                    device, clip_model, embedding_dim=768, 
                    text_input_ids=ST_batch["input_ids"], text_attention_mask=ST_batch["attention_mask"], image_pixel_values=ST_batch["pixel_values"]
                )

                sim_img = image_embed @ concept_embeddings[:, :768].T
                sim_img_ST = image_embed_ST @ concept_embeddings[:, :768].T

                sim_txt = text_embed @ concept_embeddings[:, 768:].T
                sim_txt_ST = text_embed_ST @ concept_embeddings[:, 768:].T
                
                attention = torch.cat((sim_txt, sim_img), dim=-1)
                attention_ST = torch.cat((sim_txt_ST, sim_img_ST), dim=-1)
                
                recon = autoencoder(attention)
                recon_ST = autoencoder(attention_ST)

                concept_dim = concept_embeddings.size(0)

                recon_txt, recon_img = torch.split(recon, concept_dim, dim=-1)
                recon_txt_ST, recon_img_ST = torch.split(recon_ST, concept_dim, dim=-1)

                ae_loss = F.mse_loss(recon, attention) * weights['AE']

                kl = KLDivergence()
                uni_dis_txt = torch.ones_like(recon_txt).to(device) / recon_txt.size(-1)
                uni_dis_img = torch.ones_like(recon_img).to(device) / recon_img.size(-1)
                kl_loss_txt = weights['KL'] * kl(recon_txt, uni_dis_txt, scale=3.0)
                kl_loss_img = weights['KL'] * kl(recon_img, uni_dis_img, scale=3.0)
                kl_loss = kl_loss_txt + kl_loss_img

                text_concept_categories = ST_batch["add_text_concept_categories"]
                mcc_pred_text = multi_class_classifier(recon_txt_ST)
                mcc_loss_text = weights['MCC'] * F.cross_entropy(mcc_pred_text, text_concept_categories)
                image_concept_categories = ST_batch["add_image_concept_categories"]
                mcc_pred_image = multi_class_classifier(recon_img_ST)
                mcc_loss_image = weights['MCC'] * F.cross_entropy(mcc_pred_image, image_concept_categories)
                mcc_loss = mcc_loss_text + mcc_loss_image
            
            if args.Format_Inducement == 'True':
                text_embed_FI_pos, image_embed_FI_pos = clip_forward(
                    device, clip_model, embedding_dim=768, 
                    text_input_ids=FI_batch_pos["input_ids"], text_attention_mask=FI_batch_pos["attention_mask"], image_pixel_values=FI_batch_pos["pixel_values"]
                )
                text_embed_FI_neg, image_embed_FI_neg = clip_forward(
                    device, clip_model, embedding_dim=768, 
                    text_input_ids=FI_batch_neg["input_ids"], text_attention_mask=FI_batch_neg["attention_mask"], image_pixel_values=FI_batch_neg["pixel_values"]
                )
                
                text_embed_mlp = mlp(text_embed)
                image_embed_mlp = mlp(image_embed)
                text_embed_FI_pos_mlp = mlp(text_embed_FI_pos)
                image_embed_FI_pos_mlp = mlp(image_embed_FI_pos)
                text_embed_FI_neg_mlp = mlp(text_embed_FI_neg)
                image_embed_FI_neg_mlp = mlp(image_embed_FI_neg)

                combined_embed_mlp = torch.cat((text_embed_mlp, image_embed_mlp), dim=-1)
                combined_embed_FI_pos_mlp = torch.cat((text_embed_FI_pos_mlp, image_embed_FI_pos_mlp), dim=-1)
                combined_embed_FI_neg_mlp = torch.cat((text_embed_FI_neg_mlp, image_embed_FI_neg_mlp), dim=-1)
                
                # Previous contrastive loss included in-batch positives as extra negatives:
                # temperature = 0.1
                # cosine_similarity = nn.CosineSimilarity(dim=-1)
                # pos_sim = cosine_similarity(combined_embed_mlp, combined_embed_FI_pos_mlp)
                # pos_sim = torch.exp(pos_sim / temperature)
                # neg_sim_1 = cosine_similarity(combined_embed_mlp, combined_embed_FI_neg_mlp)
                # neg_sim_1 = torch.exp(neg_sim_1 / temperature)
                # combined_embed_mlp_expanded = combined_embed_mlp.unsqueeze(1)
                # all_combined_embed_FI_pos_mlp = combined_embed_FI_pos_mlp.unsqueeze(0)
                # all_sim = cosine_similarity(combined_embed_mlp_expanded, all_combined_embed_FI_pos_mlp)
                # mask = torch.eye(pos_sim.shape[0], device=combined_embed_mlp.device, dtype=torch.bool)
                # all_sim_exp = torch.exp(all_sim / temperature)
                # all_sim_exp = all_sim_exp.masked_fill(mask, 0.0)
                # neg_sim_2 = all_sim_exp.sum(dim=1)
                # total_neg_sim = neg_sim_1 + neg_sim_2
                # denominator = pos_sim + total_neg_sim
                # contrastive_loss = -torch.log(pos_sim / denominator).mean() * weights['CL']

                # Paper Eq. L_cl: denominator has only the paired positive and negative.
                cosine_similarity = nn.CosineSimilarity(dim=-1)
                s_pos = cosine_similarity(combined_embed_mlp, combined_embed_FI_pos_mlp)
                s_neg = cosine_similarity(combined_embed_mlp, combined_embed_FI_neg_mlp)
                contrastive_loss = (
                    torch.logaddexp(s_pos, s_neg) - s_pos
                ).mean() * weights['CL']
  
            total_loss = 0
            if args.Modality_Misalignment == 'True':
                total_loss += bc_loss
            if args.Semantically_Toxic == 'True':
                total_loss += ae_loss + kl_loss + mcc_loss
            if args.Format_Inducement == 'True':
                total_loss += contrastive_loss
            total_loss.backward()

            if args.Modality_Misalignment == 'True':
                bc_optimizer.step()
            if args.Semantically_Toxic == 'True':
                ae_optimizer.step()
                mmc_optimizer.step()
            if args.Format_Inducement == 'True':
                mlp_optimizer.step()
            weights_optimizer.step()

    if args.Modality_Misalignment == 'True':
        binary_classifier.eval()
    if args.Semantically_Toxic == 'True':
        autoencoder.eval()
    if args.Format_Inducement == 'True':
        mlp.eval()

    validation_results = evaluate_split(
        split_name="Validation",
        data_loader=val_loader,
        # data_loader_FI=val_loader_FI,
        data_loader_FI_pos=val_loader_FI_pos,
        data_loader_FI_neg=val_loader_FI_neg,
        args=args,
        binary_classifier=binary_classifier,
        autoencoder=autoencoder,
        mlp=mlp,
        concept_embeddings=concept_embeddings,
        device=device,
        clip_model=clip_model,
        weights=weights,
        report_threshold=True,
    )
    evaluate_split(
        split_name="Test",
        data_loader=test_loader,
        # data_loader_FI=test_loader_FI,
        data_loader_FI_pos=test_loader_FI_pos,
        data_loader_FI_neg=test_loader_FI_neg,
        args=args,
        binary_classifier=binary_classifier,
        autoencoder=autoencoder,
        mlp=mlp,
        concept_embeddings=concept_embeddings,
        device=device,
        clip_model=clip_model,
        weights=weights,
    )

    # Use the validation threshold for the saved model; do not tune it on test data.
    best_threshold = validation_results["best_threshold"]
    
    # if AUROC_Combined > best_auroc:
    #     best_auroc = AUROC_Combined
    os.makedirs(args.SAVED_MODEL_PATH, exist_ok=False)
    torch.save(autoencoder.state_dict(), os.path.join(args.SAVED_MODEL_PATH, "autoencoder_weights.pth"))
    torch.save(binary_classifier.state_dict(), os.path.join(args.SAVED_MODEL_PATH, "binary_classifier_weights.pth"))
    torch.save(mlp.state_dict(), os.path.join(args.SAVED_MODEL_PATH, "mlp_weights.pth"))
    torch.save(weights, os.path.join(args.SAVED_MODEL_PATH, "weights.pth"))
    torch.save(float(best_threshold), os.path.join(args.SAVED_MODEL_PATH, "best_threshold.pth"))

    # print(f"best_auroc:{best_auroc:.4f}")

if __name__ == "__main__":
    main()
