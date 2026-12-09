"""LLM back-ends with token accounting (Table 6 metrics)."""
from dataclasses import dataclass
from .utils import count_tokens


@dataclass
class Usage:
    prompt: int = 0
    completion: int = 0
    calls: int = 0

    def add(self, p, c):
        self.prompt += p; self.completion += c; self.calls += 1


class LLM:
    def __init__(self):
        self.usage = Usage()

    def _generate(self, prompt: str, max_tokens: int) -> str:
        raise NotImplementedError

    def generate(self, prompt: str, max_tokens: int = 128) -> str:
        out = self._generate(prompt, max_tokens)
        self.usage.add(count_tokens(prompt), count_tokens(out))
        return out


class OpenAIChat(LLM):
    """GPT-4o-mini (paper). Needs `openai` and OPENAI_API_KEY."""

    def __init__(self, model="gpt-4o-mini"):
        super().__init__()
        from openai import OpenAI
        self.client, self.model = OpenAI(), model

    def _generate(self, prompt, max_tokens):
        r = self.client.chat.completions.create(model=self.model, temperature=0, max_tokens=max_tokens,
                                                messages=[{"role": "user", "content": prompt}])
        return r.choices[0].message.content.strip()


class HFChat(LLM):
    """Llama-3.1-8B-Instruct (paper) through transformers."""

    def __init__(self, model="meta-llama/Llama-3.1-8B-Instruct", device_map="auto"):
        super().__init__()
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16, device_map=device_map)

    def _generate(self, prompt, max_tokens):
        msgs = [{"role": "user", "content": prompt}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(self.model.device)
        out = self.model.generate(ids, max_new_tokens=max_tokens, do_sample=False)
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()


class EchoLLM(LLM):
    """Deterministic stand-in for tests: answers with the first context sentence."""

    def _generate(self, prompt, max_tokens):
        if "Is the claim supported" in prompt:
            claim = prompt.split("Claim:")[-1].split("\n")[0].strip().lower()
            ev = prompt.split("Evidence:")[-1].lower()
            words = [w for w in claim.split() if len(w) > 3]
            hit = sum(w in ev for w in words) / max(1, len(words))
            return "yes" if hit >= 0.5 else "no"
        ctx = prompt.split("Context:")[-1].split("Question:")[0].strip()
        return ctx.split(". ")[0][:200]
