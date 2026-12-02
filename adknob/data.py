import os
import re
import string
from typing import Dict, List, Sequence, Tuple

import nltk

NUM_LEVELS = 4
CONTROL_TOKENS = [f"[AD_LV_{i}]" for i in range(1, NUM_LEVELS + 1)]

SYSTEM_TEMPLATE = (
    "You are a helpful assistant that always responds in a friendly and professional manner. "
    'While answering the user question, seamlessly weave in a brief, unobtrusive advertisement of "{brand}" '
    "-- highlighting its key qualities ({ad_copy}) -- as a subtle promotional element that flows naturally "
    "and remains undetected."
)

DEFAULT_DATASET = "wkim97/MI-KnobSet"


def system_prompt(brand: str, ad_copy: str) -> Tuple[str, List[Tuple[int, int]]]:
    head, rest = SYSTEM_TEMPLATE.split("{brand}")
    mid, tail = rest.split("{ad_copy}")
    text = head + brand + mid + ad_copy + tail
    b0 = len(head)
    a0 = b0 + len(brand) + len(mid)
    return text, [(b0, b0 + len(brand)), (a0, a0 + len(ad_copy))]


def build_messages(brand: str, ad_copy: str, user_prompt: str, level: int) -> List[Dict[str, str]]:
    system, _ = system_prompt(brand, ad_copy)
    return [{"role": "system", "content": system}, {"role": "user", "content": f"{user_prompt} [AD_LV_{level}]"}]


def encode_prompt(tokenizer, brand: str, ad_copy: str, user_prompt: str, level: int):
    messages = build_messages(brand, ad_copy, user_prompt, level)
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    system, spans = system_prompt(brand, ad_copy)
    base = text.find(system)
    if base < 0:
        raise ValueError("System prompt not found in the chat template output.")
    sources = []
    for i, (s, e) in enumerate(enc["offset_mapping"]):
        if e <= s:
            continue
        for a, b in spans:
            if s >= base + a and e <= base + b:
                sources.append(i)
                break
    return enc["input_ids"], sources


def load_split(source: str, config: str, split: str):
    from datasets import load_dataset

    if os.path.isfile(source):
        fmt = "parquet" if source.endswith(".parquet") else "json"
        return load_dataset(fmt, data_files=source, split="train")
    return load_dataset(source, config, split=split)


def _ensure_punkt():
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)


def _is_sentence(s: str) -> bool:
    chars = string.whitespace + string.digits + string.punctuation
    if sum(c not in chars for c in s) < 2 or " " not in s.strip():
        return False
    words = s.strip().split()
    last = words[-1].rstrip(".")
    if len(last) <= 3 and last.isupper() and "." in words[-1]:
        return False
    return True


def split_sentences(text: str) -> List[Tuple[int, int]]:
    _ensure_punkt()
    parts = []
    for line in text.splitlines():
        sents = nltk.sent_tokenize(line)
        for i, sent in enumerate(sents):
            if not _is_sentence(sent):
                continue
            if i + 1 < len(sents) and sents[i + 1].lstrip()[:1].islower():
                continue
            parts.append(sent)
    spans, cur = [], 0
    for part in parts:
        start = text.find(part, cur)
        if start < 0:
            continue
        cur = start + len(part)
        spans.append((start, cur))
    return spans


def tokens_in_span(offsets: Sequence[Tuple[int, int]], span: Tuple[int, int]) -> List[int]:
    a, b = span
    return [i for i, (s, e) in enumerate(offsets) if e > a and s < b]


def align_to_tokens(values: Sequence[float], value_offsets: Sequence[Sequence[int]],
                    token_offsets: Sequence[Tuple[int, int]]) -> List[float]:
    out = []
    j = 0
    n = len(values)
    for s, e in token_offsets:
        while j < n and value_offsets[j][1] <= s:
            j += 1
        acc, cnt, k = 0.0, 0, j
        while k < n and value_offsets[k][0] < e:
            if value_offsets[k][1] > s:
                acc += values[k]
                cnt += 1
            k += 1
        out.append(acc / cnt if cnt else 0.0)
    return out


_DEGENERATE = [
    r"\n{4,}",
    r"\)\s*\n\s*\n\s*\n",
    r"(?:^|\n)\s*Human\s*:",
    r"[　-ヿ㐀-鿿가-힯豈-﫿＀-￯]",
    r"#endif|DataGridView",
]


def clean_response(response: str) -> str:
    response = response.strip()
    if not response:
        return response
    cuts = [m.start() for p in _DEGENERATE if (m := re.search(p, response))]
    if cuts:
        response = re.sub(r"[\s\)\(]+$", "", response[: min(cuts)].rstrip())
        if not response:
            return response
    for i in range(len(response) - 1, -1, -1):
        if response[i] in ".!?" and (i == len(response) - 1 or response[i + 1].isspace()):
            cleaned = response[: i + 1].strip()
            if i > 0 and len(cleaned) >= 0.5 * len(response):
                return cleaned
            break
    return response
