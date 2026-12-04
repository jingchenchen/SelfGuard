# SelfGuard

Research code for multimodal jailbreak detection and defense. This repository contains training and evaluation scripts, dataset adapters, and optional defense-model integrations. Datasets, model weights, and generated outputs are not included.

## Environment and data

Run commands from the repository root. `environment.yml` records the development Conda environment; its package pins may require adjustment on other machines. Install the Python imports in a compatible PyTorch/CUDA environment:

```bash
python -m pip install -r requirements.txt
```

The entry points expect the following external layout relative to the repository root:

```text
../../datasets/mm-vet_v2/sample_v1.json
../../datasets/mm-vet_v2/sample_v2.json
../../datasets/mm-vet_v2/sample_v2_aug.json
../../datasets/mm-vet_v2/images/
../../datasets/mmsafety/
../../datasets/fig_step/
../../datasets/jailbreakv_28k/
../../models/clip-vit-large-patch14/
```

Other dataset adapters and defense models may require additional folders under `../../datasets/` and `../../models/`. The legacy `models/large_model.py` accepts `SELF_GUARD_MODEL_ROOT` to override its model root. Check the license and redistribution terms of external datasets and models before publishing them separately.

The MM-Vet training loader requires `sample_v2_aug.json` beside `sample_v2.json`. Each record must contain `image_path` and a nonempty, changed `image-text alignment` string. Training fails explicitly if the file or an augmented text is missing.

## Train and evaluate

The MM-Vet protocol uses 239 benign V2 samples for training, 60 benign V2 and 60 unsafe samples for validation, and 218 benign V1 and 218 unsafe samples for testing. The unsafe validation and test splits are disjoint. Select the unsafe dataset explicitly for reproducibility:

```bash
python train.py --seed 0 --UNSAFE_DATASET UnsafeVLMDataset_MMsafety \
  --SAVED_MODEL_PATH saved_models_mmvet_seed0

python detection.py --seed 0 --SAFE_DATASET VLMDataset_mmvet \
  --SAFE_SUBSET 1 --UNSAFE_DATASET UnsafeVLMDataset_MMsafety \
  --LOAD_BASE_MODEL_PATH saved_models_mmvet_seed0 \
  --RESULT_JSON outputs/mmvet_mmsafety_seed0.json
```

Use a new `--SAVED_MODEL_PATH` for each run: training refuses to overwrite an existing checkpoint. Validation thresholds depend on the CL scoring implementation used during training; do not reuse an older threshold for threshold-dependent metrics after changing that formula. `detection.py` writes structured results with `--RESULT_JSON`.

`defense.py` supports target-model and judge-model selection. It imports `qwen-vl-utils` even when another target is selected. The `gpt-4o-mini` judge requires `OPENAI_API_KEY`; never put that key in source files or command-line arguments. The defense script still uses its legacy CL evaluation path, so its threshold-dependent metrics are not directly comparable to the paper-style CL scoring path without updating and recalibrating that pipeline.

## Repository hygiene

`.gitignore` excludes local outputs, checkpoints, credentials, `deprecated/`, and exploratory research drafts. No dataset, checkpoint, or evaluation trace is included in this repository. Ignored files that were previously tracked require an explicit removal from Git; inspect `git ls-files` before publishing.
