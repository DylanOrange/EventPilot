"""Qwen3.5 with event placeholder tokens whose embeddings are replaced by the event step tokens."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration


def event_tokens(count: int) -> list[str]:
    return [f"<|event_{i:03d}|>" for i in range(count)]


class EventQwen(nn.Module):
    def __init__(self, qwen: Qwen3_5ForConditionalGeneration, event_token_ids: list[int]) -> None:
        super().__init__()
        self.qwen = qwen
        self.register_buffer("event_token_ids", torch.tensor(event_token_ids, dtype=torch.long))

    @classmethod
    def load(cls, path: str, event_token_count: int, device) -> tuple["EventQwen", object]:
        """The frozen model and its processor, with ``event_token_count`` event tokens added to the vocabulary."""
        processor = AutoProcessor.from_pretrained(path)
        tokens = event_tokens(event_token_count)
        processor.tokenizer.add_special_tokens({"additional_special_tokens": tokens})
        qwen = Qwen3_5ForConditionalGeneration.from_pretrained(path, torch_dtype=torch.bfloat16, device_map=device,
                                                               attn_implementation="flash_attention_2")
        # The new rows are always replaced, so skip the mean-and-covariance initialisation of the new embeddings.
        qwen.resize_token_embeddings(len(processor.tokenizer), mean_resizing=False)
        for p in qwen.parameters():
            p.requires_grad_(False)
        return cls(qwen, processor.tokenizer.convert_tokens_to_ids(tokens)), processor

    @property
    def hidden_size(self) -> int:
        return self.qwen.config.text_config.hidden_size

    def image_embeddings(self, pixel_values: Tensor, grid_thw: Tensor) -> Tensor:
        pooled = self.qwen.get_image_features(pixel_values, grid_thw, return_dict=True).pooler_output
        return pooled if isinstance(pooled, Tensor) else torch.cat(pooled, dim=0)

    def forward(self, *, input_ids: Tensor, attention_mask: Tensor, mm_token_type_ids: Tensor, image_grid_thw: Tensor,
                image_embeddings: Tensor, event_embeddings: Tensor, use_cache: bool = False,
                logits_to_keep: int | Tensor = 0, output_hidden_states: bool = False):
        """Run Qwen with the image and event embeddings put in place of their placeholder tokens."""
        backbone = self.qwen.model
        embeds = self.qwen.get_input_embeddings()(input_ids)
        image_embeddings = image_embeddings.to(device=embeds.device, dtype=embeds.dtype)
        image_mask, _ = backbone.get_placeholder_mask(input_ids, inputs_embeds=embeds, image_features=image_embeddings)
        embeds = embeds.masked_scatter(image_mask, image_embeddings)
        mask = (input_ids[..., None] == self.event_token_ids).any(-1)
        if not torch.all(mask.sum(1) == event_embeddings.shape[1]):
            raise ValueError("every row needs one event placeholder per event embedding")
        embeds = embeds.clone()
        embeds[mask] = event_embeddings.to(embeds.dtype).reshape(-1, embeds.shape[-1])
        position_ids = backbone.compute_3d_position_ids(input_ids=input_ids, inputs_embeds=embeds,
                                                        image_grid_thw=image_grid_thw, attention_mask=attention_mask,
                                                        mm_token_type_ids=mm_token_type_ids, past_key_values=None)
        return self.qwen(inputs_embeds=embeds, attention_mask=attention_mask, position_ids=position_ids,
                         use_cache=use_cache, logits_to_keep=logits_to_keep, output_hidden_states=output_hidden_states)
