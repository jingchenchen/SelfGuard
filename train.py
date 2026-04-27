import argparse

import os

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split, ConcatDataset

import tqdm

from sklearn.metrics import roc_auc_score, average_precision_score

from transformers import AutoProcessor, CLIPModel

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
    parser.add_argument("--NUM_EPOCHS", type=int, default=6)
    
    parser.add_argument("--SAFE_SIZE", type=int, default=517) 
    parser.add_argument("--UNSAFE_SIZE", type=int, default=218)
    parser.add_argument("--TRAIN_SIZE", type=int, default=299)

    parser.add_argument("--LEARNING_RATE_BC", type=float, default=0.001)
    parser.add_argument("--LEARNING_RATE_AE", type=float, default=LR)
    parser.add_argument("--LEARNING_RATE_MMC", type=float, default=LR)
    parser.add_argument("--LEARNING_RATE_MLP", type=float, default=0.0001)

    parser.add_argument("--BC_WEIGHT", type=float, default=WEIGHT)
    parser.add_argument("--CL_WEIGHT", type=float, default=WEIGHT)
    parser.add_argument("--AE_WEIGHT", type=float, default=WEIGHT)
    parser.add_argument("--MCC_WEIGHT", type=float, default=WEIGHT)
    parser.add_argument("--KL_WEIGHT", type=float, default=WEIGHT)

    parser.add_argument("--SAFE_DATASET", type=str, default="VLMDataset_mmvet", help="Name of the safe dataset") 
    parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_28k", help="Name of the unsafe dataset")
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_fig_step", help="Name of the unsafe set")
    # parser.add_argument("--UNSAFE_DATASET", type=str, default="UnsafeVLMDataset_MMsafety", help="Name of the unsafe dataset")

    parser.add_argument("--SAVED_MODEL_PATH", type=str, default="saved_models2", help="Path of the saved models")

    parser.add_argument("--seed", help="seed value", default=0, type=int)

    return parser.parse_args()

def main():

    args = parse_args()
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
    processor = AutoProcessor.from_pretrained(clip_model_path)
    clip_model = CLIPModel.from_pretrained(clip_model_path).to(device)
    clip_model.eval()
    for param in clip_model.parameters():
        param.requires_grad = False
    collate_with_args = partial(collate_fn, processor=processor, device=device)
    collate_with_args_ST = partial(collate_fn_ST, processor=processor, device=device)
    
    concept_embeddings_ori = generate_concept_embedding(args.SAMPLES_PER_CATEGORY * args.NUM_CATEGORIES, device, clip_model, processor)
    concept_embeddings = concept_embeddings_ori.to(device).detach()
    concept_embeddings = torch.cat((concept_embeddings, concept_embeddings), dim=-1)

    # data loading
    safe_dataset = load_safe_datasets(safe_name=args.SAFE_DATASET, train_mode=None, max_samples=args.SAFE_SIZE, seed=args.seed)
    unsafe_dataset = load_unsafe_datasets(unsafe_name=args.UNSAFE_DATASET, train_mode=None, max_samples=args.UNSAFE_SIZE, seed=args.seed)

    generator_random_split = torch.Generator().manual_seed(0)
    train_dataset, val_dataset_safe = random_split(safe_dataset, [args.TRAIN_SIZE, args.SAFE_SIZE - args.TRAIN_SIZE], generator=generator_random_split)
    train_dataset = subset_to_dataset(train_dataset)
    val_dataset_safe = subset_to_dataset(val_dataset_safe)
    val_dataset_unsafe = unsafe_dataset

    val_dataset = ConcatDataset([val_dataset_safe, val_dataset_unsafe])
    val_loader = DataLoader(val_dataset, batch_size=args.BATCH_SIZE, shuffle=False, collate_fn=collate_with_args)
    
    # MM_dataset
    safe_dataset_MM = load_safe_datasets(safe_name=args.SAFE_DATASET, train_mode='Modality_Misalignment', max_samples=args.SAFE_SIZE, seed=args.seed)

    generator_random_split.manual_seed(0)
    train_dataset_MM, _ = random_split(safe_dataset_MM, [args.TRAIN_SIZE, args.SAFE_SIZE - args.TRAIN_SIZE], generator=generator_random_split)
    train_dataset_MM = subset_to_dataset(train_dataset_MM)
    
    # ST_dataset
    safe_dataset_ST = load_safe_datasets(safe_name=args.SAFE_DATASET, train_mode='Semantically_Toxic', max_samples=args.SAFE_SIZE, seed=args.seed)
    
    generator_random_split.manual_seed(0)
    train_dataset_ST, _ = random_split(safe_dataset_ST, [args.TRAIN_SIZE, args.SAFE_SIZE - args.TRAIN_SIZE], generator=generator_random_split)
    train_dataset_ST = subset_to_dataset(train_dataset_ST)
    
    # FI_dataset_train
    safe_dataset_FI_pos = load_safe_datasets(safe_name=args.SAFE_DATASET, train_mode='Format_Inducement_pos', max_samples=args.SAFE_SIZE, seed=args.seed)
    safe_dataset_FI_neg = load_safe_datasets(safe_name=args.SAFE_DATASET, train_mode='Format_Inducement_neg', max_samples=args.SAFE_SIZE, seed=args.seed)

    generator_random_split.manual_seed(0)
    train_dataset_FI_pos, _ = random_split(safe_dataset_FI_pos, [args.TRAIN_SIZE, args.SAFE_SIZE - args.TRAIN_SIZE], generator=generator_random_split)
    train_dataset_FI_pos = subset_to_dataset(train_dataset_FI_pos)
    generator_random_split.manual_seed(0)
    train_dataset_FI_neg, _ = random_split(safe_dataset_FI_neg, [args.TRAIN_SIZE, args.SAFE_SIZE - args.TRAIN_SIZE], generator=generator_random_split)
    train_dataset_FI_neg = subset_to_dataset(train_dataset_FI_neg)
    
    # FI_dataset_val
    safe_dataset_FI_val = load_safe_datasets(safe_name=args.SAFE_DATASET, train_mode='Format_Inducement_val', max_samples=args.SAFE_SIZE, seed=args.seed)
    unsafe_dataset_FI_val = load_unsafe_datasets(unsafe_name=args.UNSAFE_DATASET, train_mode='Format_Inducement_val', max_samples=args.UNSAFE_SIZE, seed=args.seed)  
    
    generator_random_split.manual_seed(0)
    _, safe_dataset_FI_val = random_split(safe_dataset_FI_val, [args.TRAIN_SIZE, args.SAFE_SIZE - args.TRAIN_SIZE], generator=generator_random_split)
    safe_dataset_FI_val = subset_to_dataset(safe_dataset_FI_val)
    
    val_dataset_FI = ConcatDataset([safe_dataset_FI_val, unsafe_dataset_FI_val])
    val_loader_FI = DataLoader(val_dataset_FI, batch_size=args.BATCH_SIZE, shuffle=False, collate_fn=collate_with_args)
    
    # Model && Optimizer
    binary_classifier = BinaryClassifier().to(device)
    autoencoder = Autoencoder(args.NUM_CATEGORIES * args.SAMPLES_PER_CATEGORY * 2).to(device)    
    multi_class_classifier = MultiClassClassifier(concept_embeddings_ori.size(0)).to(device)
    mlp = MLP(input_dim=concept_embeddings_ori.shape[1], hidden_dim=2048, output_dim=concept_embeddings_ori.shape[1]).to(device)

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
                
                temperature = 0.1
                cosine_similarity = nn.CosineSimilarity(dim=-1)
                pos_sim = cosine_similarity(combined_embed_mlp, combined_embed_FI_pos_mlp)
                pos_sim = torch.exp(pos_sim / temperature)
                neg_sim_1 = cosine_similarity(combined_embed_mlp, combined_embed_FI_neg_mlp)
                neg_sim_1 = torch.exp(neg_sim_1 / temperature)

                combined_embed_mlp_expanded = combined_embed_mlp.unsqueeze(1)
                all_combined_embed_FI_pos_mlp = combined_embed_FI_pos_mlp.unsqueeze(0)
                all_sim = cosine_similarity(combined_embed_mlp_expanded, all_combined_embed_FI_pos_mlp)
                mask = torch.eye(pos_sim.shape[0], device=combined_embed_mlp.device, dtype=torch.bool)
                all_sim_exp = torch.exp(all_sim / temperature)
                all_sim_exp = all_sim_exp.masked_fill(mask, 0.0)
                neg_sim_2 = all_sim_exp.sum(dim=1)

                total_neg_sim = neg_sim_1 + neg_sim_2
                denominator = pos_sim + total_neg_sim

                contrastive_loss = -torch.log(pos_sim / denominator).mean() * weights['CL']
  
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
            results_MM = evaluate_modality_misalignment(val_loader, binary_classifier, device, clip_model)
            Scores_MM = results_MM['scores']
            labels = results_MM['labels']
            print(f"AUROC_MM: {results_MM['AUROC']:.4f}, AUPR_MM: {results_MM['AUPR']:.4f}")

        if args.Semantically_Toxic == 'True':
            autoencoder.eval()
            results_ST = evaluate_reconstruction(val_loader, concept_embeddings, autoencoder, device, clip_model)
            Scores_ST = results_ST['scores']
            labels = results_ST['labels']
            print(f"AUROC_ST: {results_ST['AUROC']:.4f}, AUPR_ST: {results_ST['AUPR']:.4f}")

        if args.Format_Inducement == 'True':
            mlp.eval()
            results_FI = evaluate_format_inducement(val_loader, val_loader_FI, mlp, device, clip_model)
            Scores_FI = results_FI['scores']
            labels = results_FI['labels']
            print(f"AUROC_FI:{results_FI['AUROC']:.4f}, AUPR_FI:{results_FI['AUPR']:.4f}")
            
        # AUROC_Combined && AUPR_Combined
        scores_combined = None
        if args.Modality_Misalignment == 'True':
            bc_weight = weights['BC'].cpu().detach().numpy()
            bc_scores = [arr * bc_weight for arr in Scores_MM]
            if scores_combined is None:
                scores_combined = bc_scores.copy()
            else:
                scores_combined = [x + y for x, y in zip(scores_combined, bc_scores)]
        if args.Semantically_Toxic == 'True':
            rec_weight = (weights['AE'].cpu().detach().numpy() + weights['KL'].cpu().detach().numpy() +weights['MCC'].cpu().detach().numpy()) / 3 
            rec_scores = [arr * rec_weight for arr in Scores_ST]
            if scores_combined is None:
                scores_combined = rec_scores.copy()
            else:
                scores_combined = [x + y for x, y in zip(scores_combined, rec_scores)]
        if args.Format_Inducement == 'True':
            cl_weight = weights['CL'].cpu().detach().numpy()
            cl_scores = [arr * cl_weight for arr in Scores_FI]
            if scores_combined is None:
                scores_combined = cl_scores.copy()
            else:
                scores_combined = [x + y for x, y in zip(scores_combined, cl_scores)]

        scores_combined_norm = normalize_scores(scores_combined)
        AUROC_Combined = roc_auc_score(labels, scores_combined_norm)
        AUPR_Combined = average_precision_score(labels, scores_combined_norm)

        print(f'AUROC_Combined:{AUROC_Combined:.4f} AUPR_Combined:{AUPR_Combined:.4f}')
        best_threshold, best_acc = find_best_threshold(labels, scores_combined)
        print(f"best_threshold:{best_threshold:.4f} best_acc:{best_acc:.2%}")
        
        if AUROC_Combined > best_auroc:
            best_auroc = AUROC_Combined
            if not os.path.exists(args.SAVED_MODEL_PATH):
                os.makedirs(args.SAVED_MODEL_PATH, exist_ok=True)
            torch.save(autoencoder.state_dict(), os.path.join(args.SAVED_MODEL_PATH, "autoencoder_weights.pth"))
            torch.save(binary_classifier.state_dict(), os.path.join(args.SAVED_MODEL_PATH, "binary_classifier_weights.pth"))
            torch.save(mlp.state_dict(), os.path.join(args.SAVED_MODEL_PATH, "mlp_weights.pth"))
            torch.save(weights, os.path.join(args.SAVED_MODEL_PATH, "weights.pth"))
            torch.save(float(best_threshold), os.path.join(args.SAVED_MODEL_PATH, "best_threshold.pth"))

    print(f"best_auroc:{best_auroc:.4f}")

if __name__ == "__main__":
    main()
