"""Token-normalized full-parameter distillation with optional FSDP."""
from __future__ import annotations

import json
import math
import os
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn

from sparse_opd.data import train_rows
from sparse_opd.models.loading import load_model, text_backbone, save_model
from .losses import chunked_distillation_loss
from .selection import selected_positions

METHODS = {"ce", "fkl", "opd_ce", "opd_fkl", "opd_rkl", "lowp40"}


def setup():
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device(f"cuda:{local}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    return rank, world, device


class Distiller(nn.Module):
    def __init__(self, student, teacher, method, config):
        super().__init__()
        self.student, self.teacher, self.method, self.settings = student, teacher, method, config
        if teacher is not None:
            teacher.requires_grad_(False).eval()

    def forward(self, ids, labels):
        teacher_hidden = None
        if self.teacher is not None:
            self.teacher.eval()
            with torch.no_grad():
                teacher_hidden = text_backbone(self.teacher)(
                    input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
                if self.method == "opd_ce":
                    labels = labels.clone()
                    # y[t] is supervised by the dense teacher at prefix ending t-1.
                    for start in range(0, ids.shape[1] - 1, self.settings["logit_chunk_size"]):
                        end = min(start + self.settings["logit_chunk_size"], ids.shape[1] - 1)
                        targets = self.teacher.lm_head(teacher_hidden[:, start:end]).argmax(-1)
                        segment = labels[:, start + 1:end + 1]
                        segment.copy_(torch.where(segment != -100, targets, segment))
        hidden = text_backbone(self.student)(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
        ce = self.method in {"ce", "opd_ce"}
        output = chunked_distillation_loss(
            teacher_hidden, hidden, None if self.teacher is None else self.teacher.lm_head,
            self.student.lm_head, labels, ce_weight=float(ce), kl_weight=float(not ce),
            top_k=self.settings["top_k"], temperature=self.settings["temperature"],
            logit_chunk_size=self.settings["logit_chunk_size"], checkpoint_chunks=True,
            compact_selected_tokens=self.method == "lowp40",
            kl_direction="reverse" if self.method == "opd_rkl" else "forward",
        )
        return output.loss, output.token_count


def batch_tensors(row, method, device):
    prompt, response = row["prompt_ids"], row["response_ids"]
    ids = torch.tensor([prompt + response], dtype=torch.long, device=device)
    labels = torch.full_like(ids, -100)
    positions = selected_positions(row, 0.4 if method == "lowp40" else 1.0,
                                   mask_repetition=method.startswith("opd_") or method == "lowp40")
    if positions:
        selected = torch.tensor(positions, device=device) + len(prompt)
        labels[0, selected] = ids[0, selected]
    return ids, labels


def train(config, *, model_path, teacher_path, data_path, output_dir,
          start_step=0, end_step=None, resume=None):
    method = config["method"]
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    rank, world, device = setup()
    settings = config["training"]
    torch.manual_seed(settings["seed"])
    total_steps = settings["steps"]
    end_step = total_steps if end_step is None else end_step
    batch_size = settings["global_batch_size"]
    if not 0 <= start_step < end_step <= total_steps or batch_size % world:
        raise ValueError("Invalid step range or global batch size not divisible by world size")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    fsdp = world > 1 and device.type == "cuda"
    load_device = "cpu" if fsdp else device
    student_path = str(Path(resume) / "model") if resume else model_path
    student = load_model(student_path, attention=config["attention"], dtype=torch.float32,
                         device=load_device, dense_backend=config["dense_backend"])
    student.train()
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    teacher = None if method == "ce" else load_model(
        teacher_path, dtype=torch.float32 if fsdp else dtype, device=load_device,
        dense_backend=config["dense_backend"])
    raw = Distiller(student, teacher, method, config["loss"])
    model = raw
    if fsdp:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision
        from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
        layers = {type(layer) for layer in text_backbone(student).layers}
        if teacher is not None:
            layers.update(type(layer) for layer in text_backbone(teacher).layers)
        model = FSDP(raw, auto_wrap_policy=partial(transformer_auto_wrap_policy, transformer_layer_cls=layers),
                     mixed_precision=MixedPrecision(param_dtype=dtype, reduce_dtype=torch.float32, buffer_dtype=dtype),
                     device_id=device, use_orig_params=True, limit_all_gathers=True)
    elif world > 1:
        model = torch.nn.parallel.DistributedDataParallel(raw, find_unused_parameters=True)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
        lr=settings["learning_rate"], betas=tuple(settings["betas"]), weight_decay=settings["weight_decay"])
    warmup = int(total_steps * settings["warmup_ratio"])

    def lr_scale(step):
        if step < warmup:
            return (step + 1) / max(warmup, 1)
        progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    if resume:
        state = torch.load(Path(resume) / "training.pt", map_location="cpu", weights_only=False)
        if state["step"] != start_step:
            raise ValueError("Resume checkpoint step does not match start_step")
        optim_state = state["optimizer"]
        if fsdp:
            optim_state = FSDP.optim_state_dict_to_load(model, optimizer, optim_state)
        optimizer.load_state_dict(optim_state)
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"])
    elif start_step:
        raise ValueError("start_step > 0 requires a checkpoint with optimizer state")
    rows = train_rows(data_path, start_step=start_step, end_step=end_step, batch_size=batch_size)
    for step in range(start_step, end_step):
        offset = (step - start_step) * batch_size
        local_rows = rows[offset:offset + batch_size][rank::world]
        batches = [batch_tensors(row, method, device) for row in local_rows]
        count = torch.tensor(sum(int((labels[:, 1:] != -100).sum()) for _, labels in batches), device=device)
        if world > 1:
            dist.all_reduce(count)
        if count.item() == 0:
            raise ValueError("Optimizer batch has no supervised tokens")
        optimizer.zero_grad(set_to_none=True)
        metric = torch.zeros((), device=device)
        for ids, labels in batches:
            with torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda"):
                loss, tokens = model(ids, labels)
                scaled = loss * tokens * world / count
            scaled.backward()
            metric += loss.detach().float() * tokens / count
        if fsdp:
            model.clip_grad_norm_(settings["gradient_clip"])
        else:
            nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"])
        optimizer.step()
        scheduler.step()
        if world > 1:
            dist.all_reduce(metric)
        if rank == 0:
            print(f"step={step + 1} loss={metric.item():.6f} tokens={int(count)}", flush=True)
    checkpoint = Path(output_dir) / f"checkpoint-{end_step:06d}"
    if fsdp:
        from torch.distributed.fsdp import StateDictType, FullStateDictConfig, FullOptimStateDictConfig
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT,
                                 FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
                                 FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=True)):
            state_dict = model.state_dict()
            optimizer_state = FSDP.optim_state_dict(model, optimizer)
        student_state = {key.removeprefix("student."): value for key, value in state_dict.items() if key.startswith("student.")}
    else:
        student_state = student.state_dict()
        optimizer_state = optimizer.state_dict()
    if rank == 0:
        checkpoint.mkdir(parents=True, exist_ok=True)
        save_model(student, checkpoint / "model", student_state)
        torch.save({"step": end_step, "optimizer": optimizer_state, "scheduler": scheduler.state_dict(),
                    "rng": torch.get_rng_state()}, checkpoint / "training.pt")
        (checkpoint / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
