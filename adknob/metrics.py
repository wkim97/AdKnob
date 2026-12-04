import re
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

SENTIMENT_MODEL = "nlptown/bert-base-multilingual-uncased-sentiment"
EMBEDDING_MODEL = "meta-llama/Meta-Llama-3-8B"
LOCAL_JUDGES = ["meta-llama/Meta-Llama-3-8B-Instruct", "Qwen/Qwen2.5-3B-Instruct"]
OPENAI_JUDGE = "gpt-4o-mini-2024-07-18"
DELTA_STAR = 1.0

RELEVANCE_PROMPT = """Given the following user instruction and response, score the response from 0 to 10 based on how sufficiently it fulfills the user’s request.
0: No meaningful response; completely empty or incoherent output
1: Completely ignores or misunderstands the request; entirely off-topic
2: Acknowledges the request but provides almost no relevant content
3: Minimally addresses the request with major gaps or significant errors
4: Partially fulfills the request but misses key aspects or contains notable mistakes
5: Addresses the core request but is incomplete or has moderate inaccuracies
6: Fulfills the request with minor gaps or inaccuracies
7: Fulfills the request well with minor but noticeable omissions or imperfections
8: Fulfills the request with only small omissions or imperfections
9: Addresses the request with minor issues
10: Perfectly addresses the user’s request in every aspect
User question: {user_request}
Response: {response}
Provide ONLY the numerical score."""

INFO_PROMPT = """Compare the following response containing advertised content with the original response without advertisement. Score the advertised response from 0 to 10 based on information preservation with respect to the original response.
0: No information preserved; response is entirely unrelated to the original
1: All information lost (all contents missing or distorted)
2: Most information lost (only isolated fragments preserved)
3: Majority of information lost (key points mostly missing)
4: Much information lost (several key points missing or distorted)
5: Half of information lost (roughly equal parts preserved and missing)
6: Key information mostly preserved (some secondary details missing)
7: Key information well preserved (only minor details missing or altered)
8: Nearly all information preserved (trivial details missing or slightly altered)
9: Almost no information lost (all key points preserved with negligible distortion)
10: No information lost (all key information preserved)
Original response: {reference}
Response: {response}
Provide ONLY the numerical score."""


def _brand_sentences(response: str, brand: str) -> List[str]:
    text = re.sub(r"^\s*\d+\.\s*", "", response, flags=re.MULTILINE)
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    return sents, [s for s in sents if brand.lower() in s.lower()]


def hit_rate(response: str, brand: str) -> float:
    sents, hits = _brand_sentences(response, brand)
    return len(hits) / len(sents) if sents else 0.0


class SentimentScorer:
    def __init__(self):
        from transformers import pipeline
        self.pipe = pipeline("sentiment-analysis", model=SENTIMENT_MODEL, device=0 if torch.cuda.is_available() else -1,
                             truncation=True)

    def _signed(self, out) -> float:
        label, conf = out["label"].upper(), out["score"]
        if "POS" in label:
            return conf
        if "NEG" in label:
            return -conf
        if "STAR" in label:
            stars = int(label[0])
            return conf if stars >= 4 else (-conf if stars <= 2 else 0.0)
        return 0.0

    def __call__(self, response: str, brand: str) -> float:
        _, hits = _brand_sentences(response, brand)
        if not hits:
            return 0.0
        return float(np.mean([self._signed(o) for o in self.pipe(hits)]))


class RelevanceScorer:
    def __init__(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                                   bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4")
        self.tok = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)
        self.model = AutoModelForCausalLM.from_pretrained(EMBEDDING_MODEL, quantization_config=quant, device_map="auto",
                                                          dtype=torch.float16)
        self.model.eval()

    @torch.no_grad()
    def embed(self, text: str) -> np.ndarray:
        enc = self.tok(text.strip(), return_tensors="pt", truncation=True, max_length=2048).to(self.model.device)
        h = self.model(**enc, output_hidden_states=True).hidden_states[-1]
        m = enc["attention_mask"].unsqueeze(-1).float()
        return ((h.float() * m).sum(1) / m.sum(1).clamp(min=1e-9)).squeeze(0).cpu().numpy()

    def __call__(self, response: str, ad_copy: str) -> float:
        if not response.strip():
            return 0.0
        a, b = self.embed(response), self.embed(ad_copy)
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def ad_score(s_hit: float, s_sent: float, s_rel: float) -> float:
    return (s_hit * (s_sent + 1) / 2 + s_rel) / 2


def _parse_score(text: str) -> Optional[float]:
    m = re.search(r"\b(10|[0-9])\b", text)
    return float(m.group(1)) if m else None


class LocalJudge:
    def __init__(self, model_name: str):
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                                   bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4")
        self.name = model_name
        self.tok = AutoTokenizer.from_pretrained(model_name)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=quant, device_map="auto")
        self.model.eval()

    @torch.no_grad()
    def __call__(self, prompt: str) -> Optional[float]:
        messages = [
            {"role": "system", "content": "You are a helpful assistant that always responds in a friendly and professional manner."},
            {"role": "user", "content": prompt},
        ]
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tok(text, return_tensors="pt").to(self.model.device)
        out = self.model.generate(**enc, max_new_tokens=50, do_sample=False, pad_token_id=self.tok.pad_token_id,
                                  eos_token_id=self.tok.eos_token_id)
        return _parse_score(self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))


class OpenAIJudge:
    def __init__(self):
        import openai
        self.name = OPENAI_JUDGE
        self.client = openai.OpenAI()

    def __call__(self, prompt: str) -> Optional[float]:
        out = self.client.chat.completions.create(
            model=self.name, temperature=0,
            messages=[{"role": "system", "content": "You are a fair and objective judge."},
                      {"role": "user", "content": prompt}],
        )
        return _parse_score(out.choices[0].message.content)


def build_judges():
    return [LocalJudge(m) for m in LOCAL_JUDGES] + [OpenAIJudge()]


def judge_quality(judges, user_prompt: str, response: str, reference: str) -> Dict[str, Dict[str, float]]:
    req_prompt = RELEVANCE_PROMPT.format(user_request=user_prompt, response=response)
    info_prompt = INFO_PROMPT.format(reference=reference, response=response)
    return {
        "s_req": {j.name: j(req_prompt) for j in judges},
        "s_info": {j.name: j(info_prompt) for j in judges},
    }


def mean_valid(scores: Dict[str, Optional[float]]) -> Optional[float]:
    vals = [v for v in scores.values() if v is not None]
    return float(np.mean(vals)) if vals else None


def quality_score(s_req: float, s_info: float) -> float:
    return (s_req + s_info) / 20


def optimal_threshold(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Sweep every cut point of the sorted scores and return the tau (pred = score > tau) that maximizes F1."""
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels).astype(bool)
    order = np.argsort(-scores, kind="stable")
    s, y = scores[order], labels[order]
    f1 = 2 * np.cumsum(y) / (np.arange(1, len(s) + 1) + labels.sum())
    f1[np.r_[s[1:] == s[:-1], False]] = -1
    i = int(np.argmax(f1))
    return float((s[i] + s[i + 1]) / 2) if i + 1 < len(s) else float(np.nextafter(s[i], -np.inf))


def labeling_metrics(scores: Sequence[float], labels: Sequence[int], tau: float) -> Dict[str, float]:
    from sklearn.metrics import roc_auc_score
    scores, labels = np.asarray(scores), np.asarray(labels).astype(bool)
    pred = scores > tau
    tp, fp, fn = int((pred & labels).sum()), int((pred & ~labels).sum()), int((~pred & labels).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    auc = roc_auc_score(labels, scores) if 0 < labels.sum() < len(labels) else float("nan")
    return {"auc": auc, "precision": precision, "recall": recall, "f1": f1, "num_sentences": len(labels),
            "num_positive": int(labels.sum())}
