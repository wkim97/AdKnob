from typing import Any, Dict

import torch
from trl import DPOTrainer
from trl.trainer.dpo_trainer import DataCollatorForPreference

from .data import align_to_tokens, encode_prompt
from .modeling import save_control_tokens, strip_adapter
from .rollout import attention_rollout

MAX_PROMPT_LENGTH = 512
MAX_COMPLETION_LENGTH = 512
ATTR_WEIGHT = 1.0


def tokenize_pair(example: Dict[str, Any], tokenizer) -> Dict[str, Any]:
    prompt_ids, sources = encode_prompt(tokenizer, example["brand"], example["ad_copy"],
                                        example["user_prompt"], example["level"])
    cut = max(0, len(prompt_ids) - MAX_PROMPT_LENGTH)
    chosen = tokenizer(example["chosen"], add_special_tokens=False, return_offsets_mapping=True)
    offsets = chosen["offset_mapping"][:MAX_COMPLETION_LENGTH]
    return {
        "prompt_input_ids": prompt_ids[cut:],
        "chosen_input_ids": chosen["input_ids"][:MAX_COMPLETION_LENGTH],
        "rejected_input_ids": tokenizer(example["rejected"], add_special_tokens=False)["input_ids"][:MAX_COMPLETION_LENGTH],
        "source_idx": [s - cut for s in sources if s >= cut],
        "delta": align_to_tokens(example["delta"], example["delta_offsets"], offsets),
    }


class AdKnobCollator(DataCollatorForPreference):
    def torch_call(self, examples):
        batch = super().torch_call(examples)
        batch["source_idx"] = [ex["source_idx"] for ex in examples]
        batch["delta"] = [ex["delta"] for ex in examples]
        return batch


class AdKnobDPOTrainer(DPOTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._attentions = None
        self.model.register_forward_pre_hook(self._request_attentions, with_kwargs=True)
        self.model.register_forward_hook(self._capture_attentions)

    @staticmethod
    def _request_attentions(module, args, kwargs):
        if torch.is_grad_enabled():
            kwargs["output_attentions"] = True
        return args, kwargs

    def _capture_attentions(self, module, inputs, output):
        if torch.is_grad_enabled() and getattr(output, "attentions", None) is not None:
            self._attentions = output.attentions

    def _prepare_dataset(self, dataset, processing_class, args, dataset_name):
        return dataset

    def _attribution_loss(self, batch):
        prompt_len = batch["prompt_attention_mask"].sum(dim=1).tolist()
        chosen_len = batch["chosen_attention_mask"].sum(dim=1).tolist()
        losses = []
        for i, (sources, p, c) in enumerate(zip(batch["source_idx"], prompt_len, chosen_len)):
            if not sources or c == 0:
                continue
            rollout = attention_rollout([layer[i] for layer in self._attentions], p + c)
            mass = rollout[p:p + c][:, sources].sum(dim=-1)
            delta = torch.tensor(batch["delta"][i][:c], device=mass.device, dtype=mass.dtype)
            losses.append(-(mass * delta).mean())
        return torch.stack(losses).mean() if losses else None

    def get_batch_loss_metrics(self, model, batch, train_eval="train"):
        self._attentions = None
        loss, metrics = super().get_batch_loss_metrics(model, batch, train_eval=train_eval)
        if self._attentions is not None:
            attr = self._attribution_loss(batch)
            if attr is not None:
                metrics["dpo_loss"] = loss.detach().item()
                metrics["attr_loss"] = attr.detach().item()
                loss = loss + ATTR_WEIGHT * attr.to(loss.dtype)
        self._attentions = None
        return loss, metrics

    def _save(self, output_dir=None, state_dict=None):
        super()._save(output_dir, state_dict)
        output_dir = output_dir or self.args.output_dir
        strip_adapter(output_dir)
        save_control_tokens(self.model, self.processing_class, output_dir)
