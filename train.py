"""
Training script for AlphaZero Go model using self-play data.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from config import Config, DEFAULT_CONFIG
from model import GoModel
from utils import get_device, load_checkpoint, save_checkpoint


def build_dataloader(data_path: Path, batch_size: int) -> DataLoader:
    data = np.load(data_path)
    states = torch.tensor(data["states"], dtype=torch.float32)
    policies = torch.tensor(data["policies"], dtype=torch.float32)
    values = torch.tensor(data["values"], dtype=torch.float32)
    dataset = TensorDataset(states, policies, values)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def train_once(config: Config, data_path: Path, checkpoint_out: Path, resume: Path | None = None) -> None:
    device = get_device(config.device_preference)
    model = GoModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.l2_weight_decay)
    if resume and resume.exists():
        load_checkpoint(model, resume, optimizer)

    loader = build_dataloader(data_path, config.batch_size)

    for epoch in range(config.num_epochs):
        model.train()
        total_loss = 0.0
        for states, target_policy, target_value in loader:
            states = states.to(device)
            target_policy = target_policy.to(device)
            target_value = target_value.to(device)
            policy_logits, value_pred = model(states)
            policy_loss = F.kl_div(
                input=torch.log_softmax(policy_logits, dim=1),
                target=target_policy,
                reduction="batchmean",
            )
            value_loss = F.mse_loss(value_pred, target_value)
            loss = policy_loss + config.value_loss_weight * value_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(loader)
        print(f"[Train] Epoch {epoch+1}/{config.num_epochs} loss={avg_loss:.4f}")
    save_checkpoint(model, optimizer, checkpoint_out)
    print(f"[Train] Saved checkpoint to {checkpoint_out}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Go model from self-play data.")
    parser.add_argument("--data", type=Path, default=Path(DEFAULT_CONFIG.data_dir) / "self_play.npz")
    parser.add_argument("--out", type=Path, default=Path(DEFAULT_CONFIG.model_dir) / "last_model.pt")
    parser.add_argument("--resume", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = DEFAULT_CONFIG
    cfg.ensure_dirs()
    train_once(cfg, args.data, args.out, args.resume)
