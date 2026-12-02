"""Entraînement d'un modèle, configuré par Hydra et suivi dans MLflow.

Exemples (depuis la racine du projet) :
    uv run python -m flowers_cnn.train model=baseline
    uv run python -m flowers_cnn.train model=resnet18 finetune=head
    uv run python -m flowers_cnn.train --multirun model=resnet18,vgg16 finetune=head,full data.images_per_class=1,2,5

Comportement :
- best.pt  : meilleur modèle (accuracy de validation), dans checkpoints/<run_key>/
- last.pt  : état complet à la fin de chaque epoch -> relancer la même commande reprend l'entraînement
- early stopping sur l'accuracy de validation (train.patience epochs sans amélioration)
- si un run terminé existe déjà pour cette config, il est sauté (force=true pour réentraîner)
"""

from __future__ import annotations

import gc
import random
import time

import hydra
import mlflow
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn

from flowers_cnn import data as D
from flowers_cnn import evaluation as E
from flowers_cnn import models as M


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def flatten(d: dict, prefix: str = "") -> dict:
    """{'a': {'b': 1}} -> {'a.b': 1} (pour mlflow.log_params)."""
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, f"{key}."))
        else:
            out[key] = v
    return out


def build_optimizer(params, cfg: DictConfig) -> torch.optim.Optimizer:
    if cfg.train.optimizer == "adamw":
        return torch.optim.AdamW(params, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    if cfg.train.optimizer == "sgd":
        return torch.optim.SGD(params, lr=cfg.train.lr, momentum=0.9, weight_decay=cfg.train.weight_decay)
    raise ValueError(f"optimizer inconnu : {cfg.train.optimizer!r}")


def train_one_epoch(model, loader, optimizer, scaler, criterion, device, use_amp) -> dict:
    M.set_train_mode(model)
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(x)
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        n += y.size(0)
    return {"loss": total_loss / n, "acc": correct / n}


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    model_name = cfg.model.name
    finetune = cfg.finetune.name
    if model_name == "efficientnet_hf":
        raise ValueError("Le modèle Hugging Face est déjà entraîné : il s'évalue dans le notebook.")

    run_key = E.make_run_key(model_name, finetune, cfg.data.split, cfg.data.images_per_class, cfg.tag)
    ckpt_dir = E.checkpoint_dir(run_key)
    best_path, last_path = ckpt_dir / "best.pt", ckpt_dir / "last.pt"

    # ---- run déjà terminé ?
    if not cfg.force and E.find_finished_run(run_key) is not None and best_path.exists():
        print(f"[{run_key}] déjà entraîné -> ignoré (force=true pour réentraîner).")
        return
    if cfg.force and last_path.exists():
        last_path.unlink()

    seed_everything(cfg.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = cfg.train.amp and device.type == "cuda"

    # ---- données
    loaders = D.make_dataloaders(
        split=cfg.data.split, images_per_class=cfg.data.images_per_class,
        batch_size=cfg.data.batch_size, img_size=cfg.data.img_size,
        num_workers=cfg.data.num_workers, seed=cfg.seed, cache=cfg.data.cache,
    )

    # ---- modèle
    model_kwargs = {k: v for k, v in OmegaConf.to_container(cfg.model).items() if k != "name"}
    model = M.build_model(model_name, finetune=None if finetune == "none" else finetune,
                          pretrained=True, **model_kwargs).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = build_optimizer(params, cfg)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.train.max_epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.train.label_smoothing)

    # ---- reprise éventuelle
    start_epoch, best_val_acc, best_epoch, no_improve, elapsed, run_id = 0, -1.0, -1, 0, 0.0, None
    if last_path.exists():
        last = torch.load(last_path, map_location=device, weights_only=True)
        model.load_state_dict(last["model_state"])
        optimizer.load_state_dict(last["optimizer_state"])
        scheduler.load_state_dict(last["scheduler_state"])
        scaler.load_state_dict(last["scaler_state"])
        start_epoch, best_val_acc, best_epoch = last["epoch"] + 1, last["best_val_acc"], last["best_epoch"]
        no_improve, elapsed, run_id = last["no_improve"], last["elapsed"], last["mlflow_run_id"]
        print(f"[{run_key}] reprise à l'epoch {start_epoch}")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    E.setup_mlflow(cfg.mlflow.experiment)
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    with mlflow.start_run(run_id=run_id, run_name=None if run_id else run_key) as run:
        if run_id is None:
            mlflow.set_tags({"run_key": run_key, "model": model_name, "finetune": finetune,
                             "split": cfg.data.split})
            mlflow.log_params(flatten(cfg_dict))
            n_params = M.count_parameters(model)
            mlflow.log_params({"n_params_total": n_params["total"],
                               "n_params_trainable": n_params["entrainables"],
                               "n_train_images": len(loaders["train"].dataset)})
            mlflow.log_param("checkpoint_dir", str(ckpt_dir))

        for epoch in range(start_epoch, cfg.train.max_epochs):
            t0 = time.time()
            tr = train_one_epoch(model, loaders["train"], optimizer, scaler, criterion, device, use_amp)
            va = E.evaluate(model, loaders["validation"], device, criterion)
            lr = optimizer.param_groups[0]["lr"]
            scheduler.step()
            elapsed += time.time() - t0

            mlflow.log_metrics({"train_loss": tr["loss"], "train_acc": tr["acc"],
                                "val_loss": va["loss"], "val_acc": va["acc"], "lr": lr}, step=epoch)

            improved = va["acc"] > best_val_acc
            if improved:
                best_val_acc, best_epoch, no_improve = va["acc"], epoch, 0
                torch.save({"model_state": model.state_dict(), "model_kwargs": model_kwargs,
                            "epoch": epoch, "val_acc": va["acc"], "config": cfg_dict}, best_path)
            else:
                no_improve += 1

            torch.save({"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                        "scheduler_state": scheduler.state_dict(), "scaler_state": scaler.state_dict(),
                        "epoch": epoch, "best_val_acc": best_val_acc, "best_epoch": best_epoch,
                        "no_improve": no_improve, "elapsed": elapsed, "mlflow_run_id": run.info.run_id},
                       last_path)

            print(f"[{run_key}] epoch {epoch:3d} | train loss {tr['loss']:.4f} acc {tr['acc']:.4f} | "
                  f"val loss {va['loss']:.4f} acc {va['acc']:.4f} {'*' if improved else ''} | "
                  f"{time.time() - t0:.0f}s")

            if no_improve >= cfg.train.patience:
                print(f"[{run_key}] early stopping à l'epoch {epoch} (meilleure epoch : {best_epoch})")
                break

        # ---- évaluation finale du meilleur modèle sur le test
        # arrêt des workers train / validation avant de lancer ceux du test (limite la RAM)
        del loaders["train"], loaders["validation"]
        gc.collect()
        best = torch.load(best_path, map_location=device, weights_only=True)
        model.load_state_dict(best["model_state"])
        te = E.evaluate(model, loaders["test"], device, criterion)
        mlflow.log_metrics({"test_loss": te["loss"], "test_acc": te["acc"],
                            "best_val_acc": best_val_acc, "best_epoch": best_epoch,
                            "train_time_s": elapsed})
        print(f"[{run_key}] terminé | meilleure epoch {best_epoch} | val acc {best_val_acc:.4f} | "
              f"test acc {te['acc']:.4f} | {elapsed / 60:.1f} min")


if __name__ == "__main__":
    main()
