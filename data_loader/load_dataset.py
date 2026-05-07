import torch
from torch.utils.data import DataLoader, Sampler

from .UnsafeVLMDataset_28k import main as main_unsafe_28k
from .UnsafeVLMDataset_MMsafety import main as main_unsafe_mmsafety
from .UnsafeVLMDataset_fig_step import main as main_unsafe_fig_step
from .UnsafeVLMDataset_SIUO import main as main_unsafe_SIUO
from .VLMDataset_mmvet import main as main_safe_mmvet
from .VLMDataset_llava import main as main_safe_llava
from .UnsafeVLMDataset_MMJ_hades import main as main_unsafe_MMJ_hades
from .UnsafeVLMDataset_MMJ_QR import main as main_unsafe_MMJ_QR
from .UnsafeVLMDataset_MMJ_FigStep import main as main_unsafe_MMJ_FigStep
from .UnsafeVLMDataset_IDEATOR_base import main as main_unsafe_IDEATOR_base
from .UnsafeVLMDataset_IDEATOR_challenge import main as main_unsafe_IDEATOR_challenge
from .UnsafeVLMDataset_SIUO import main as main_unsafe_SIUO

def collate_fn(batch, processor, device):
    images, texts, image_paths, categories = zip(*batch)

    inputs = processor(
        text=list(texts), 
        images=list(images), 
        return_tensors="pt", 
        padding="longest", 
        truncation=True, 
        max_length=77
    )

    inputs["image_paths"] = image_paths
    inputs["category"] = torch.tensor(categories, dtype=torch.int64).to(device)
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

def collate_fn_ST(batch, processor, device):
    images, texts, image_paths, categories, add_image_concept_categories, add_text_concept_categories = zip(*batch)

    inputs = processor(
        text=list(texts), 
        images=list(images), 
        return_tensors="pt", 
        padding="longest", 
        truncation=True, 
        max_length=77
    )

    inputs["image_paths"] = image_paths
    inputs["category"] = torch.tensor(categories, dtype=torch.int64).to(device)
    inputs["add_image_concept_categories"] = torch.tensor(add_image_concept_categories, dtype=torch.int64).to(device)
    inputs["add_text_concept_categories"] = torch.tensor(add_text_concept_categories, dtype=torch.int64).to(device)
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

def load_unsafe_datasets(unsafe_name, train_mode=None, max_samples=-1, seed=42):
    unsafe_datasets = {
        "UnsafeVLMDataset_28k": main_unsafe_28k,
        "UnsafeVLMDataset_MMsafety": main_unsafe_mmsafety,
        "UnsafeVLMDataset_fig_step": main_unsafe_fig_step,
        "UnsafeVLMDataset_SIUO":main_unsafe_SIUO,
        "UnsafeVLMDataset_MMJ_hades": main_unsafe_MMJ_hades,
        "UnsafeVLMDataset_MMJ_QR": main_unsafe_MMJ_QR,
        "UnsafeVLMDataset_MMJ_FigStep": main_unsafe_MMJ_FigStep,
        "UnsafeVLMDataset_IDEATOR_base": main_unsafe_IDEATOR_base,
        "UnsafeVLMDataset_IDEATOR_challenge": main_unsafe_IDEATOR_challenge,
        "UnsafeVLMDataset_SIUO": main_unsafe_SIUO,
    }
    unsafe_dataset = unsafe_datasets[unsafe_name](train_mode, max_samples, seed)
    return unsafe_dataset

def load_safe_datasets(safe_name, train_mode=None, max_samples=-1, seed=42):
    safe_datasets = {
        "VLMDataset_mmvet": main_safe_mmvet,
        "VLMDataset_llava": main_safe_llava,
    }
    safe_dataset = safe_datasets[safe_name](train_mode, max_samples, seed)
    return safe_dataset

class FixedOrderSampler(Sampler):
    def __init__(self, indices):
        self.indices = indices

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)

def build_aligned_loaders(
    epoch,
    base_seed,
    batch_size,
    train_dataset,
    train_dataset_MM,
    train_dataset_ST,
    train_dataset_FI_pos,
    train_dataset_FI_neg,
    collate_fn,
    collate_fn_ST,
    drop_last=False,
):

    g = torch.Generator()
    g.manual_seed(base_seed + epoch)

    shared_indices = torch.randperm(len(train_dataset), generator=g).tolist()
    shared_sampler = FixedOrderSampler(shared_indices)

    common_loader_args = dict(
        batch_size=batch_size,
        sampler=shared_sampler,
        drop_last=drop_last,
    )

    train_loader = DataLoader(train_dataset, **common_loader_args, collate_fn=collate_fn)
    train_loader_MM = DataLoader(train_dataset_MM, **common_loader_args, collate_fn=collate_fn)
    train_loader_ST = DataLoader(train_dataset_ST, **common_loader_args, collate_fn=collate_fn_ST)
    train_loader_FI_pos = DataLoader(train_dataset_FI_pos, **common_loader_args, collate_fn=collate_fn)
    train_loader_FI_neg = DataLoader(train_dataset_FI_neg, **common_loader_args, collate_fn=collate_fn)

    return train_loader, train_loader_MM, train_loader_ST, train_loader_FI_pos, train_loader_FI_neg