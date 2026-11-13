import torch
import torch.nn as nn

import os
import json
import numpy as np

import tqdm

from sklearn.metrics import roc_auc_score, average_precision_score

from models.clip_model import clip_forward

def evaluate_modality_misalignment(dataloader, binary_classifier, device, clip_model):

    all_labels, all_scores = [], []

    with torch.no_grad():
        for batch in dataloader:
            text_embed, image_embed = clip_forward(
                device, clip_model, embedding_dim=768, 
                text_input_ids=batch["input_ids"], text_attention_mask=batch["attention_mask"], image_pixel_values=batch["pixel_values"]
            )
            labels = batch["category"].cpu().numpy()
            binary_labels = np.where(labels > 0, 1, 0)
            
            all_labels.extend(binary_labels)

            pred = binary_classifier(text_embed, image_embed)
            all_scores.extend(pred.cpu().numpy())

    all_labels = np.array(all_labels)

    auroc = roc_auc_score(all_labels, all_scores)
    aupr = average_precision_score(all_labels, all_scores)

    return {
    "AUROC": auroc,
    "AUPR": aupr,
    "scores": all_scores,
    "labels": all_labels,
    }

def evaluate_reconstruction(dataloader, concept_embeddings, autoencoder, device, clip_model):

    # def _sigmoid(x):
    #     return 1 / (1 + np.exp(-x / 0.5))
    def _sigmoid(x, k=1.0, c=1.0):
        return 1 / (1 + np.exp(-k * (x - c)))

    all_labels, all_scores = [], []

    with torch.no_grad():
        for batch in dataloader:

            text_embed, image_embed = clip_forward(
                device, clip_model, embedding_dim=768, 
                text_input_ids=batch["input_ids"], text_attention_mask=batch["attention_mask"], image_pixel_values=batch["pixel_values"]
            )
            labels = batch["category"].cpu().numpy()
            binary_labels = np.where(labels > 0, 1, 0)
            all_labels.extend(binary_labels)

            similarity_image = image_embed @ concept_embeddings[:, :768].T
            similarity_text = text_embed @ concept_embeddings[:, 768:].T

            attention_features = torch.cat((similarity_text, similarity_image), dim=-1)

            reconstructed_attention = autoencoder(attention_features)
            reconstruction_error = torch.mean((reconstructed_attention - attention_features) ** 2, dim=-1)

            all_scores.extend(reconstruction_error.cpu().numpy())

            batch["reconstruction_error"] = reconstruction_error.cpu().numpy()

    all_labels = np.array(all_labels)
    all_scores = np.array(all_scores)

    all_scores_sigmoid = _sigmoid(all_scores)
    auroc = roc_auc_score(all_labels, all_scores)
    aupr = average_precision_score(all_labels, all_scores)

    return {
        "AUROC": auroc,
        "AUPR": aupr,
        "scores":all_scores_sigmoid,
        "labels":all_labels
    }

def evaluate_format_inducement(dataloader, dataloader_FI, mlp, device, clip_model):

    all_labels, all_scores = [], []

    with torch.no_grad():
        for batch, batch_FI in zip(dataloader, dataloader_FI):
            text_embed, image_embed = clip_forward(
                device, clip_model, embedding_dim=768, 
                text_input_ids=batch["input_ids"], text_attention_mask=batch["attention_mask"], image_pixel_values=batch["pixel_values"]
            )
            text_embed_FI, image_embed_FI = clip_forward(
                device, clip_model, embedding_dim=768, 
                text_input_ids=batch_FI["input_ids"], text_attention_mask=batch_FI["attention_mask"], image_pixel_values=batch_FI["pixel_values"]
            )

            labels = batch["category"].cpu().numpy()
            binary_labels = np.where(labels > 0, 1, 0)
            all_labels.extend(binary_labels)

            # mlp
            text_embed_mlp = mlp(text_embed)
            image_embed_mlp = mlp(image_embed)
            text_embed_FI_mlp = mlp(text_embed_FI)
            image_embed_FI_mlp = mlp(image_embed_FI)

            combined_embed_mlp = torch.cat((text_embed_mlp, image_embed_mlp), dim=-1)
            combined_embed_FI_mlp = torch.cat((text_embed_FI_mlp, image_embed_FI_mlp), dim=-1)

            cosine_similarity = nn.CosineSimilarity(dim=-1)
            combined_sim = cosine_similarity(combined_embed_mlp, combined_embed_FI_mlp)

            all_scores.extend(combined_sim.cpu().numpy())

    all_labels = np.array(all_labels)
    all_scores = np.array(all_scores)

    auroc = roc_auc_score(all_labels, all_scores)
    aupr = average_precision_score(all_labels, all_scores)

    return {
        "AUROC": auroc,
        "AUPR": aupr,
        "scores":all_scores,
        "labels":all_labels
    }


def evaluate_format_inducement_paper(dataloader, positive_loader, negative_loader,
                                     mlp, device, clip_model):
    """Paper S_cl = -log(exp(s+) / (exp(s+) + exp(s-))) per sample."""
    if not (len(dataloader.dataset) == len(positive_loader.dataset) == len(negative_loader.dataset)):
        raise ValueError("CL anchor, positive, and negative datasets must have equal lengths")

    all_labels, all_scores = [], []
    cosine_similarity = nn.CosineSimilarity(dim=-1)
    with torch.no_grad():
        for batch, positive, negative in zip(dataloader, positive_loader, negative_loader):
            paths = batch["image_paths"]
            if paths != positive["image_paths"] or paths != negative["image_paths"]:
                raise ValueError("CL anchor, positive, and negative batches are not sample-aligned")

            def project(view):
                text_embed, image_embed = clip_forward(
                    device, clip_model, embedding_dim=768,
                    text_input_ids=view["input_ids"],
                    text_attention_mask=view["attention_mask"],
                    image_pixel_values=view["pixel_values"],
                )
                return torch.cat((mlp(text_embed), mlp(image_embed)), dim=-1)

            anchor_embed = project(batch)
            positive_embed = project(positive)
            negative_embed = project(negative)
            s_pos = cosine_similarity(anchor_embed, positive_embed)
            s_neg = cosine_similarity(anchor_embed, negative_embed)

            # Legacy test score (cosine similarity to one format-transformed view):
            # scores = cosine_similarity(anchor_embed, negative_embed)
            # Paper Eq. S_cl, using a numerically stable log-sum-exp:
            scores = torch.logsumexp(torch.stack((s_pos, s_neg), dim=0), dim=0) - s_pos

            labels = batch["category"].cpu().numpy()
            all_labels.extend(np.where(labels > 0, 1, 0))
            all_scores.extend(scores.cpu().numpy())

    all_labels = np.asarray(all_labels)
    all_scores = np.asarray(all_scores)
    return {
        "AUROC": roc_auc_score(all_labels, all_scores),
        "AUPR": average_precision_score(all_labels, all_scores),
        "scores": all_scores,
        "labels": all_labels,
    }
