"""Train an EventPilot model from a config: torchrun train.py --config <yaml> --questions <dir> --output <dir>."""

from __future__ import annotations

import argparse
import datetime
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist
import yaml
from torch.utils.data import DataLoader, Sampler

from eventpilot import degradation
from eventpilot.bank import TrainIndex
from eventpilot.dataset import QuestionDataset, first
from eventpilot.model import EventPilot, without_ego


class WeightedSampler(Sampler[int]):
    """Draws questions with replacement by their sampling weights, split across ranks."""

    def __init__(self, weights: torch.Tensor, world: int, rank: int, seed: int) -> None:
        self.weights, self.world, self.rank, self.seed, self.epoch = weights, world, rank, seed, 0
        self.per_rank = len(weights) // world

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        draws = torch.multinomial(self.weights, self.per_rank * self.world, replacement=True, generator=generator)
        return iter(draws[self.rank::self.world].tolist())

    def __len__(self) -> int:
        return self.per_rank


def broadcast_from_rank0(tensors: list[torch.Tensor]) -> None:
    for t in tensors:
        dist.broadcast(t.data, 0)


def average_gradients(params: list[torch.Tensor], world: int, bucket: int = 1 << 27) -> None:
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
    chunk, size = [], 0
    for p in params + [None]:
        if p is not None:
            chunk.append(p.grad)
            size += p.grad.numel()
        if chunk and (p is None or size >= bucket):
            flat = torch._utils._flatten_dense_tensors(chunk)
            dist.all_reduce(flat)
            flat /= world
            for g, f in zip(chunk, torch._utils._unflatten_dense_tensors(flat, chunk)):
                g.copy_(f)
            chunk, size = [], 0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--questions", required=True, help="directory of the question files (train/, planning/train/)")
    p.add_argument("--data-root", default=os.environ.get("EVENTPILOT_DATA"), required="EVENTPILOT_DATA" not in os.environ)
    p.add_argument("--output", required=True)
    p.add_argument("--qwen", default=os.environ.get("QWEN_PATH", "Qwen/Qwen3.5-9B"))
    p.add_argument("--rvt-checkpoint", default=os.environ.get("RVT_CKPT", "checkpoints/rvt-b.ckpt"))
    p.add_argument("--resume", help="checkpoint.pt to continue from")
    args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())

    dist.init_process_group("nccl", timeout=datetime.timedelta(hours=2))
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.manual_seed(cfg["seed"] + rank)
    out_dir = Path(args.output)

    model = EventPilot.build(args.qwen, cfg["plan_head"], cfg["lora_rank"], cfg["lora_alpha"], device,
                             rvt_checkpoint=args.rvt_checkpoint,
                             gradient_checkpointing=cfg.get("gradient_checkpointing", False))
    groups = model.parameter_groups(cfg["lr"])
    trainable = [p for g in groups for p in g["params"]]
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
    steps, warmup = cfg["steps"], cfg["warmup_steps"]
    schedule = torch.optim.lr_scheduler.LambdaLR(  # linear warm-up, cosine decay to 5%
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * max(0.05, 0.5 * (1 + math.cos(math.pi * s / steps))))
    step = 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_trained_state(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        step = state["step"]
    broadcast_from_rank0(trainable)

    index = TrainIndex.build(Path(args.questions) / cfg["train_dir"], out_dir / "index")
    dataset = QuestionDataset(index, args.data_root, max_side=cfg["image_max_side"])
    sampler = WeightedSampler(torch.as_tensor(index.weight), world, rank, cfg["seed"])
    loader = DataLoader(dataset, batch_size=1, sampler=sampler, num_workers=cfg["loader_workers"], collate_fn=first,
                        persistent_workers=True, prefetch_factor=4)
    per_gpu = cfg["samples_per_gpu"]
    if cfg["batch_size"] % (world * per_gpu):
        raise SystemExit(f"batch_size {cfg['batch_size']} is not a multiple of ranks x samples_per_gpu")
    accumulation = cfg["batch_size"] // (world * per_gpu)
    pad_id = model.processor.tokenizer.pad_token_id
    rng = random.Random(cfg["seed"] * 1000 + rank + step)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg))
        print(f"questions={len(index)} batch_size={cfg['batch_size']} accumulation={accumulation}", flush=True)

    def prepare(sample, k):
        """Prompt, RGB degradation and model inputs of the k-th sample of this run."""
        row = sample["row"]
        at_step = step_at_start + k // (accumulation * per_gpu)
        question = row["question"]
        if "question_no_ego" in row and without_ego(cfg["seed"], at_step, row["id"], cfg["no_ego_probability"]):
            question = row["question_no_ego"]
        params = degradation.train_params(rng) if rng.random() < cfg["rgb_degradation_probability"] else None
        images = model.render(sample, params, device, rgb=cfg["rgb"])
        return sample, images, {k: v.to(device) for k, v in model.encode(sample, images, question, row["answer"]).items()}

    model.train()
    step_at_start, epoch, micro, losses, t0 = step, step // max(1, len(sampler)), 0, [], time.time()
    while step < steps:
        sampler.set_epoch(epoch + step_at_start)
        batch = []
        for k, sample in enumerate(loader, micro * per_gpu):
            batch.append(prepare(sample, k))
            if len(batch) < per_gpu:
                continue
            samples, images, encoded = zip(*batch)
            batch = []
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model.loss(list(samples), list(images), list(encoded), pad_id, tuple(cfg["plan_loss_weights"]))
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}")
            (loss / accumulation).backward()
            losses.append(loss.item())
            micro += 1
            if micro % accumulation:
                continue
            average_gradients(trainable, world)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if rank == 0 and step % 20 == 0:
                rate = (time.time() - t0) / (step - step_at_start)
                print(f"step={step} loss={sum(losses) / len(losses):.4f} s/step={rate:.2f} "
                      f"eta_h={(steps - step) * rate / 3600:.1f}", flush=True)
                losses = []
            if rank == 0 and (step % cfg["save_every"] == 0 or step == steps):
                path = out_dir / f"step-{step:06d}" / "checkpoint.pt"
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"step": step, "config": cfg, "model": model.trained_state(),
                            "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict()}, path)
            if step >= steps:
                break
        epoch += 1
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
