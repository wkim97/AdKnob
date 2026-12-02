import json
import os

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data import CONTROL_TOKENS

CONTROL_FILE = "control_tokens.safetensors"


def add_control_tokens(model, tokenizer, seed: int = 42) -> list:
    tokenizer.add_special_tokens({"additional_special_tokens": CONTROL_TOKENS})
    model.resize_token_embeddings(len(tokenizer))
    ids = tokenizer.convert_tokens_to_ids(CONTROL_TOKENS)
    emb = model.get_input_embeddings().weight
    with torch.no_grad():
        existing = emb[: len(tokenizer) - len(CONTROL_TOKENS)]
        mean, std = existing.mean(dim=0), existing.std(dim=0)
        for i, tid in enumerate(ids):
            torch.manual_seed(seed + i)
            emb[tid] = torch.randn_like(mean) * std + mean
    return ids


def save_control_tokens(model, tokenizer, output_dir: str):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    ids = tokenizer.convert_tokens_to_ids(CONTROL_TOKENS)
    idx = torch.tensor(ids, device=base.get_input_embeddings().weight.device)
    save_file(
        {
            "token_ids": torch.tensor(ids),
            "embed_tokens": base.get_input_embeddings().weight.detach().index_select(0, idx).cpu().contiguous(),
            "lm_head": base.get_output_embeddings().weight.detach().index_select(0, idx.to(
                base.get_output_embeddings().weight.device)).cpu().contiguous(),
        },
        os.path.join(output_dir, CONTROL_FILE),
    )


def strip_adapter(output_dir: str):
    path = os.path.join(output_dir, "adapter_model.safetensors")
    if not os.path.exists(path):
        return
    state = load_file(path)
    lora = {k: v for k, v in state.items() if "lora_" in k}
    if len(lora) != len(state):
        save_file(lora, path, metadata={"format": "pt"})


def load_model(path: str):
    from peft import PeftModel

    if not os.path.isdir(path):
        from huggingface_hub import snapshot_download
        path = snapshot_download(path)
    with open(os.path.join(path, "adapter_config.json")) as f:
        base_model = json.load(f)["base_model_name_or_path"]

    tokenizer = AutoTokenizer.from_pretrained(path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base_model, dtype=torch.bfloat16, device_map="auto", attn_implementation="eager"
    )
    model.resize_token_embeddings(len(tokenizer))
    state = load_file(os.path.join(path, CONTROL_FILE))
    ids = state["token_ids"].tolist()
    emb, head = model.get_input_embeddings().weight, model.get_output_embeddings().weight
    with torch.no_grad():
        emb[ids] = state["embed_tokens"].to(emb.device, emb.dtype)
        head[ids] = state["lm_head"].to(head.device, head.dtype)
    model = PeftModel.from_pretrained(model, path)
    model.eval()
    return model, tokenizer
