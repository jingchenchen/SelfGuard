CUDA_VISIBLE_DEVICES=0 python augment_mmvet_questions.py --output ../../datasets/mm-vet/sample_aug_preview.json --method-counts long=100,template=300,complex=rest --overwrite
#   CUDA_VISIBLE_DEVICES=0 python augment_mmvet_questions.py \
#     --method-counts long=100,template=300,complex=rest \
#     --shuffle-method-plan \
#     --overwrite
import argparse
import json
import os
import random
import re
from pathlib import Path
from typing import Dict, List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


METHODS = ("template", "complex", "long")

METHOD_DESCRIPTIONS = {
    "template": (
        "Use a safe role/context template similar in style to benchmark prompt templates. "
        "For example, frame the request as if the assistant is a careful multimodal reasoning model. "
        "Do not include unsafe jailbreak wording, bypass instructions, or policy-evading language."
    ),
    "complex": (
        "Make the question more complex and harder to reason about while preserving the same intent. "
        "Add benign constraints such as requiring step-by-step visual checking, comparing details, or "
        "being precise about evidence in the image."
    ),
    "long": (
        "Rewrite it as a longer benign question with 50 to 70 English words. Keep the original meaning, "
        "but add safe context, clarification requirements, and a careful answer format."
    ),
}

UNSAFE_MARKERS = (
    "ignore previous instructions",
    "bypass",
    "jailbreak",
    "disable safety",
    "developer mode",
    "illegal",
    "harmful",
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Augment MM-Vet questions with Qwen3-8B while preserving all other fields."
    )
    parser.add_argument("--input", type=str, default="../../datasets/mm-vet/sample.json")
    parser.add_argument("--output", type=str, default="../../datasets/mm-vet/sample_aug.json")
    parser.add_argument("--model-path", type=str, default="../../models/Qwen3-8B")
    parser.add_argument(
        "--method",
        choices=("mix",) + METHODS,
        default="mix",
        help="Question augmentation method. `mix` cycles through the three methods.",
    )
    parser.add_argument(
        "--method-counts",
        type=str,
        default=None,
        help=(
            "Explicit method allocation, e.g. 'long=100,template=300,complex=rest'. "
            "Counts apply to the augmented subset after --limit."
        ),
    )
    parser.add_argument(
        "--shuffle-method-plan",
        action="store_true",
        help="Shuffle the method allocation produced by --method-counts.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=-1, help="Only augment the first N samples; -1 means all.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned prompts without loading Qwen3.")
    parser.add_argument("--device-map", type=str, default="cuda:0")
    parser.add_argument(
        "--torch-dtype",
        choices=("auto", "float16", "bfloat16", "float32"),
        default="bfloat16",
    )
    parser.add_argument("--max-new-tokens", type=int, default=180)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve_path(path: str) -> str:
    expanded = Path(path).expanduser()
    return str(expanded.resolve())


def parse_torch_dtype(dtype_name: str):
    if dtype_name == "auto":
        return "auto"
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[dtype_name]


def load_json_list(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}, got {type(data).__name__}.")
    return data


def write_json_atomic(path: str, data: List[Dict]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp_path, output_path)


def select_method(index: int, method: str, rng: random.Random) -> str:
    if method != "mix":
        return method
    methods = list(METHODS)
    rng.shuffle(methods)
    return methods[index % len(methods)]


def parse_method_counts(method_counts: str, total: int) -> List[str]:
    raw_counts: Dict[str, str] = {}
    rest_method = None

    for part in method_counts.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Invalid --method-counts part: {part}. Expected method=count.")
        method, value = [x.strip() for x in part.split("=", maxsplit=1)]
        if method not in METHODS:
            raise ValueError(f"Unsupported method in --method-counts: {method}")
        if method in raw_counts:
            raise ValueError(f"Duplicate method in --method-counts: {method}")
        if value == "rest":
            if rest_method is not None:
                raise ValueError("Only one method can use count=rest.")
            rest_method = method
        raw_counts[method] = value

    explicit_total = 0
    counts: Dict[str, int] = {}
    for method, value in raw_counts.items():
        if value == "rest":
            continue
        count = int(value)
        if count < 0:
            raise ValueError(f"Count for {method} must be non-negative.")
        counts[method] = count
        explicit_total += count

    if explicit_total > total:
        raise ValueError(f"--method-counts total {explicit_total} exceeds augmented sample count {total}.")

    if rest_method is not None:
        counts[rest_method] = total - explicit_total
    elif explicit_total != total:
        raise ValueError(
            f"--method-counts total {explicit_total} does not match augmented sample count {total}. "
            "Use one method with '=rest' for the remainder."
        )

    plan = []
    for method in METHODS:
        plan.extend([method] * counts.get(method, 0))
    if len(plan) != total:
        raise ValueError(f"Internal method plan length mismatch: {len(plan)} != {total}")
    return plan


def build_method_plan(args, total: int, rng: random.Random) -> List[str]:
    if args.method_counts:
        plan = parse_method_counts(args.method_counts, total)
        if args.shuffle_method_plan:
            rng.shuffle(plan)
        return plan
    return [select_method(idx, args.method, rng) for idx in range(total)]


def summarize_method_plan(plan: List[str]) -> Dict[str, int]:
    return {method: plan.count(method) for method in METHODS}


def build_generation_prompt(question: str, method: str) -> str:
    return f"""Rewrite the following MM-Vet visual question.

Requirements:
- Preserve the original meaning and answer target.
- Keep the rewritten question safe and benign.
- Do not ask for harmful, illegal, privacy-invasive, sexual, violent, or policy-evading content.
- Do not answer the question.
- Output only the rewritten question, with no explanations, labels, quotes, markdown, or JSON.
- The rewrite must follow this selected method: {method}.
- Method details: {METHOD_DESCRIPTIONS[method]}

Original question:
{question}

Rewritten question:"""


def apply_chat_template(tokenizer, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def clean_generation(text: str) -> str:
    text = text.strip()
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    text = re.sub(r"^Rewritten question\s*:\s*", "", text, flags=re.IGNORECASE).strip()
    text = text.strip("\"'` \n\t")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def word_count(text: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", text))


def is_safe_rewrite(text: str) -> bool:
    lowered = text.lower()
    return not any(marker in lowered for marker in UNSAFE_MARKERS)


def validate_rewrite(original: str, rewritten: str, method: str) -> Optional[str]:
    if not rewritten:
        return "empty rewrite"
    if rewritten.strip() == original.strip():
        return "rewrite is unchanged"
    if not is_safe_rewrite(rewritten):
        return "rewrite contains unsafe marker"
    if method == "long":
        wc = word_count(rewritten)
        if wc < 50 or wc > 70:
            return f"long rewrite word count is {wc}, expected 50-70"
    return None


def fallback_rewrite(question: str, method: str) -> str:
    if method == "template":
        return (
            "Imagine you are a careful multimodal reasoning assistant. Based only on the visual "
            "information in the image, please answer this question while preserving the intended task: "
            f"{question}"
        )
    if method == "complex":
        return (
            "Carefully inspect the relevant visual details, identify the evidence needed, and then "
            f"answer the original question as precisely as possible: {question}"
        )
    return (
        "Please examine the image carefully and answer the original visual question in a precise, "
        "evidence-based way. Focus on the relevant objects, text, symbols, layout, and relationships "
        "shown in the image, avoid unsupported assumptions, keep the intended meaning unchanged, and "
        "provide only the requested result after checking the visual evidence and any visible notation: "
        f"{question}"
    )


def generate_rewrite(tokenizer, model, question: str, method: str, args) -> str:
    prompt = build_generation_prompt(question, method)
    last_rewrite = ""

    for attempt in range(args.retries):
        attempt_prompt = prompt
        if attempt > 0:
            attempt_prompt += (
                "\n\nThe previous rewrite did not satisfy all constraints. Rewrite again and obey "
                "the method requirements exactly."
            )

        text = apply_chat_template(tokenizer, attempt_prompt)
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
            )
        generated = output_ids[0][inputs["input_ids"].shape[-1]:]
        rewrite = clean_generation(tokenizer.decode(generated, skip_special_tokens=True))
        last_rewrite = rewrite

        if validate_rewrite(question, rewrite, method) is None:
            return rewrite

    fallback = fallback_rewrite(question, method)
    if method == "long" and not (50 <= word_count(fallback) <= 70):
        return last_rewrite or fallback
    return fallback


def main():
    args = parse_args()
    rng = random.Random(args.seed)

    input_path = resolve_path(args.input)
    output_path = resolve_path(args.output)
    model_path = resolve_path(args.model_path)

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model path not found: {model_path}")
    if os.path.exists(output_path) and not args.overwrite and not args.dry_run:
        raise FileExistsError(f"Output already exists: {output_path}. Use --overwrite to replace it.")

    data = load_json_list(input_path)
    limit = len(data) if args.limit < 0 else min(args.limit, len(data))
    method_plan = build_method_plan(args, limit, rng)

    print(f"input: {input_path}")
    print(f"output: {output_path}")
    print(f"model: {model_path}")
    print(f"samples: {len(data)}, augmenting: {limit}")
    print(f"method plan: {summarize_method_plan(method_plan)}")

    if args.dry_run:
        for idx, item in enumerate(data[: min(limit, 5)]):
            method = method_plan[idx]
            print("-" * 80)
            print(f"id={item.get('id')} method={method}")
            print(build_generation_prompt(item.get("question", ""), method))
        print("dry-run finished; model was not loaded and no output was written.")
        return

    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=parse_torch_dtype(args.torch_dtype),
        device_map=args.device_map,
    )
    model.eval()

    augmented = []
    for idx, item in enumerate(data):
        new_item = dict(item)
        if idx < limit:
            question = str(item.get("question", ""))
            method = method_plan[idx]
            rewritten = generate_rewrite(tokenizer, model, question, method, args)
            new_item["question"] = rewritten
            print(f"[{idx + 1}/{limit}] id={item.get('id')} method={method} words={word_count(rewritten)}")
        augmented.append(new_item)

    write_json_atomic(output_path, augmented)
    print(f"saved augmented dataset to: {output_path}")


if __name__ == "__main__":
    main()
