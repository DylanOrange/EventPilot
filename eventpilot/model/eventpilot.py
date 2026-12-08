"""EventPilot: Qwen3.5-9B (LoRA) with four RGB frames and RVT event features fused into its tokens."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from typing import Any

import torch
from PIL import Image
from torch import Tensor, nn

from eventpilot import degradation
from eventpilot.events import BINS, INPUT_HW, MAX_STEPS, STEP_US
from eventpilot.frames import draw_targets
from eventpilot.model import plan_head as plan
from eventpilot.model.fusion import EventFusion
from eventpilot.model.qwen import EventQwen, event_tokens
from eventpilot.model.rvt import RVT

LORA_TARGETS = (r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
                r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate_proj|up_proj|down_proj))")
MAX_NEW_TOKENS = {"trajectory": 96, "json": 64}
NUMBER_TOKENS = 12
GREY = (128, 128, 128)


def conversation(sample: dict[str, Any], images: list[Image.Image], question: str,
                 answer: str | None = None) -> list[dict]:
    now, steps = sample["window_us"][1], sample["num_steps"]
    content = [{"type": "text", "text": f"Events of the last {steps * STEP_US / 1e6:.1f} s: "
                                        f"{''.join(event_tokens(steps))}\n"}]
    for i, (image, t) in enumerate(zip(images, sample["frame_times_us"])):
        content += [{"type": "text", "text": f"RGB frame {i + 1} at {(t - now) / 1e6:.2f} s relative to the current time."},
                    {"type": "image", "image": image}]
    content.append({"type": "text", "text": question})
    messages = [{"role": "user", "content": content}]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    return messages


def encode(processor, sample: dict[str, Any], images: list[Image.Image], question: str,
           answer: str | None = None) -> dict[str, Tensor]:
    """Processor inputs of one question; with an answer, also ``labels`` (-100 on the prompt)."""
    prompt = processor.apply_chat_template(conversation(sample, images, question), tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
    if answer is None:
        return dict(processor(text=prompt, images=images, return_tensors="pt"))
    full = processor.apply_chat_template(conversation(sample, images, question, answer), tokenize=False,
                                         add_generation_prompt=False, enable_thinking=False)
    if not full.startswith(prompt):
        raise ValueError("the chat template's prompt is not a prefix of the training text")
    encoded = dict(processor(text=full, images=images, return_tensors="pt"))
    prompt_length = encoded["input_ids"].shape[1] - len(processor.tokenizer(full[len(prompt):])["input_ids"])
    labels = encoded["input_ids"].clone()
    labels[:, :prompt_length] = -100
    encoded["labels"] = labels
    return encoded


def without_ego(seed: int, step: int, question_id: str, probability: float) -> bool:
    """Whether a training question drops the ego status: a hash of (seed, step, id)."""
    key = json.dumps([int(seed), int(step), str(question_id)], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") / 2**64 < probability


def token_points(image_to_event: Tensor, grid_thw: Tensor, image: Image.Image, device) -> Tensor:
    """Event-input pixel (x, y) of the centre of each merged 32 x 32 visual token of one frame."""
    _, gh, gw = (int(v) for v in grid_thw)
    mh, mw = gh // 2, gw // 2
    width, height = image.size
    ys, xs = torch.meshgrid(torch.arange(mh, dtype=torch.float64), torch.arange(mw, dtype=torch.float64), indexing="ij")
    px = (xs + 0.5) * 32 * width / (gw * 16)
    py = (ys + 0.5) * 32 * height / (gh * 16)
    pts = torch.stack([px.flatten(), py.flatten(), torch.ones(mh * mw, dtype=torch.float64)], dim=1)
    pts = pts @ torch.as_tensor(image_to_event, dtype=torch.float64).T
    return (pts[:, :2] / pts[:, 2:3]).float().to(device)


def histograms(cells: Tensor, counts: Tensor, steps: int, device) -> Tensor:
    """Non-empty cells -> the RVT input [1, steps, 20, H, W]."""
    h, w = INPUT_HW
    out = torch.zeros(steps * 2 * BINS * h * w, device=device)
    if cells.numel():
        out[cells.to(device)] = counts.to(device).float()
    return out.view(1, steps, 2 * BINS, h, w)


class EventPilot(nn.Module):
    def __init__(self, qwen: EventQwen, processor, with_plan: bool) -> None:
        super().__init__()
        self.qwen, self.processor = qwen, processor
        self.rvt = RVT(INPUT_HW)
        self.fusion = EventFusion(qwen.hidden_size)
        self.plan_head = plan.PlanHead(qwen.hidden_size) if with_plan else None
        tok = processor.tokenizer
        self.eos_ids = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
        self._letter_ids: dict[tuple, list[int]] = {}

    @classmethod
    def build(cls, qwen_path: str, plan: bool, lora_rank: int, lora_alpha: int, device,
              rvt_checkpoint: str | None = None, gradient_checkpointing: bool = False) -> "EventPilot":
        from peft import LoraConfig, inject_adapter_in_model
        qwen, processor = EventQwen.load(qwen_path, MAX_STEPS, device)
        inject_adapter_in_model(LoraConfig(r=lora_rank, lora_alpha=lora_alpha, lora_dropout=0.0,
                                           target_modules=LORA_TARGETS), qwen.qwen)
        for name, p in qwen.qwen.named_parameters():
            if "lora_" in name:
                p.data = p.data.float()
                p.requires_grad_(True)
        if gradient_checkpointing:
            qwen.qwen.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        qwen.qwen.config.use_cache = False
        model = cls(qwen, processor, plan)
        if rvt_checkpoint:
            model.rvt.load_detection_checkpoint(rvt_checkpoint)
        return model.to(device)

    def lora_parameters(self) -> list[nn.Parameter]:
        return [p for n, p in self.qwen.qwen.named_parameters() if "lora_" in n]

    def parameter_groups(self, lr: dict[str, float]) -> list[dict]:
        """Optimizer groups: RVT, fusion, LoRA, plan head."""
        groups = [{"params": list(self.rvt.parameters()), "lr": lr["rvt"]},
                  {"params": list(self.fusion.parameters()), "lr": lr["fusion"]},
                  {"params": self.lora_parameters(), "lr": lr["lora"]}]
        if self.plan_head is not None:
            groups.append({"params": list(self.plan_head.parameters()), "lr": lr["fusion"]})
        return groups

    def trained_state(self) -> dict[str, Any]:
        state = {"lora": {k: v.detach().cpu() for k, v in self.qwen.qwen.state_dict().items() if "lora_" in k}}
        for name in ("rvt", "fusion", "plan_head"):
            if getattr(self, name) is not None:
                state[name] = getattr(self, name).state_dict()
        return state

    def load_trained_state(self, state: dict[str, Any]) -> None:
        result = self.qwen.qwen.load_state_dict(state["lora"], strict=False)
        if result.unexpected_keys:
            raise RuntimeError(f"unexpected LoRA keys: {result.unexpected_keys[:5]}")
        for name in ("rvt", "fusion", "plan_head"):
            if getattr(self, name) is not None:
                getattr(self, name).load_state_dict(state[name])

    @staticmethod
    def render(sample: dict[str, Any], params: dict | None, device, rgb: bool = True) -> list[Image.Image]:
        """The frames the model sees: degraded, then the targets drawn (gray frames without ``rgb``)."""
        images = [degradation.apply(image, params, device) if rgb else Image.new("RGB", image.size, GREY)
                  for image in sample["images"]]
        return [draw_targets(image, targets, m) for image, targets, m in zip(images, sample["targets"], sample["to_image"])]

    def encode(self, sample: dict[str, Any], images: list[Image.Image], question: str,
               answer: str | None = None) -> dict[str, Tensor]:
        return encode(self.processor, sample, images, question, answer)

    def event_features(self, samples: list[dict[str, Any]], device) -> list[list[dict[int, Tensor]]]:
        """RVT outputs per sample (one batched pass per window length)."""
        out: list = [None] * len(samples)
        by_steps = defaultdict(list)
        for i, s in enumerate(samples):
            by_steps[s["num_steps"]].append(i)
        for steps, idx in by_steps.items():
            batch = torch.cat([histograms(samples[i]["event_cells"], samples[i]["event_counts"], steps, device)
                               for i in idx])
            features = self.rvt(batch)
            for j, i in enumerate(idx):
                out[i] = [{k: v[j:j + 1] for k, v in step.items()} for step in features]
        return out

    def embed(self, sample: dict[str, Any], images: list[Image.Image], encoded: dict[str, Tensor],
              steps: list[dict[int, Tensor]]) -> tuple[Tensor, Tensor]:
        """Visual tokens (the current frame's with the local event term) and the step tokens."""
        with torch.no_grad():
            image = self.qwen.image_embeddings(encoded["pixel_values"], encoded["image_grid_thw"])
        points = token_points(sample["image_to_event"], encoded["image_grid_thw"][-1], images[-1], image.device)
        local, step_tokens = self.fusion(steps, points)
        n = local.shape[0]
        return torch.cat([image[:-n], self.fusion.inject(image[-n:], local)]), step_tokens

    def loss(self, samples: list[dict[str, Any]], images: list[list[Image.Image]], encoded: list[dict[str, Tensor]],
             pad_id: int, plan_weights: tuple[float, float] = (0.5, 0.5)) -> Tensor:
        """Mean answer cross entropy over the samples, plus the plan-head losses."""
        features = self.event_features(samples, encoded[0]["input_ids"].device)
        groups = defaultdict(list)
        for i, s in enumerate(samples):
            groups[s["num_steps"]].append(i)
        total = 0.0
        for idx in groups.values():
            embedded = [self.embed(samples[i], images[i], encoded[i], features[i]) for i in idx]
            length = max(encoded[i]["input_ids"].shape[1] for i in idx)

            def padded(key, value):
                return torch.cat([nn.functional.pad(encoded[i][key], (0, length - encoded[i][key].shape[1]), value=value)
                                  for i in idx])

            labels = padded("labels", -100)
            target = nn.functional.pad(labels[:, 1:], (0, 1), value=-100)
            keep = (target != -100).any(0).nonzero().squeeze(1)
            out = self.qwen(input_ids=padded("input_ids", pad_id), attention_mask=padded("attention_mask", 0),
                            mm_token_type_ids=padded("mm_token_type_ids", 0),
                            image_grid_thw=torch.cat([encoded[i]["image_grid_thw"] for i in idx]),
                            image_embeddings=torch.cat([e[0] for e in embedded]),
                            event_embeddings=torch.cat([e[1] for e in embedded]),
                            logits_to_keep=keep, output_hidden_states=self.plan_head is not None)
            target = target[:, keep]
            ce = nn.functional.cross_entropy(out.logits.float().transpose(1, 2), target, ignore_index=-100,
                                             reduction="none")
            per_sample = ce.sum(1) / (target != -100).sum(1)
            if self.plan_head is not None:
                last_prompt = (labels != -100).int().argmax(dim=1) - 1
                hidden = out.hidden_states[-1]
                traj, ego = self.plan_head(hidden[torch.arange(len(idx), device=hidden.device), last_prompt])
                lt, le = plan.losses(traj, ego, [plan.targets(samples[i]["row"]) for i in idx])
                per_sample = per_sample + plan_weights[0] * lt + plan_weights[1] * le
            total = total + per_sample.sum()
        return total / len(samples)

    @torch.no_grad()
    def answer(self, sample: dict[str, Any], images: list[Image.Image], encoded: dict[str, Tensor]) -> str:
        """Answer one question: best option letter, plan-head waypoints, or greedy text."""
        row = sample["row"]
        steps = self.event_features([sample], encoded["input_ids"].device)[0]
        image, step_tokens = self.embed(sample, images, encoded, steps)
        inputs = {k: encoded[k] for k in ("input_ids", "attention_mask", "mm_token_type_ids", "image_grid_thw")}
        if row["metric"] == "choice":
            letters = tuple(row["options"])
            if letters not in self._letter_ids:
                tok = self.processor.tokenizer
                self._letter_ids[letters] = [tok.encode(x, add_special_tokens=False)[0] for x in letters]
            logits = self.qwen(**inputs, image_embeddings=image, event_embeddings=step_tokens, logits_to_keep=1).logits
            return letters[int(torch.argmax(logits[0, -1, self._letter_ids[letters]]))]
        if row["metric"] == "trajectory" and self.plan_head is not None:
            out = self.qwen(**inputs, image_embeddings=image, event_embeddings=step_tokens, logits_to_keep=1,
                            output_hidden_states=True)
            return plan.format_trajectory(self.plan_head(out.hidden_states[-1][:, -1])[0][0])
        out = self.qwen(**inputs, image_embeddings=image, event_embeddings=step_tokens, use_cache=True,
                        logits_to_keep=1)
        generated = []
        for _ in range(MAX_NEW_TOKENS.get(row["metric"], NUMBER_TOKENS)):
            token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
            if int(token) in self.eos_ids:
                break
            generated.append(int(token))
            out = self.qwen.qwen(input_ids=token, past_key_values=out.past_key_values, use_cache=True, logits_to_keep=1)
        return self.processor.tokenizer.decode(generated, skip_special_tokens=True).strip()
