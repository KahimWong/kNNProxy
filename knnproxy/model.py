"""Load a causal LM and capture the input to its final feed-forward block."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def final_mlp(model):
    """The same last-FFN-input representation used by the research code."""
    base = getattr(model, "model", None)
    if base is not None and hasattr(base, "layers"):
        return base.layers[-1].mlp  # Llama, Mistral, Qwen2
    transformer = getattr(model, "transformer", None)
    if transformer is not None and hasattr(transformer, "h"):
        return transformer.h[-1].mlp  # Falcon, GPT-Neo
    raise ValueError(f"Unsupported model architecture: {type(model).__name__}")


class ProxyModel:
    def __init__(self, model_name, adapter=None, device="cuda:0", dtype="bfloat16"):
        self.device = torch.device(device)
        self.model_name = model_name
        self.adapter = adapter
        torch_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16,
                       "float32": torch.float32}[dtype]
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if not self.tokenizer.is_fast:
            raise ValueError("A fast tokenizer is required for assistant-turn boundaries.")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch_dtype, trust_remote_code=True
        ).to(self.device).eval()
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter).merge_and_unload().eval()
        self.hidden = None
        self.hook = final_mlp(self.model).register_forward_pre_hook(self._capture)

    def _capture(self, _module, inputs):
        self.hidden = inputs[0].detach()

    @torch.inference_mode()
    def forward_ids(self, ids):
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.device).unsqueeze(0)
        logits = self.model(input_ids=ids).logits[0].float()
        return logits, self.hidden[0].float()

    def close(self):
        self.hook.remove()
