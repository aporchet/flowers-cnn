"""Évaluation des modèles et accès aux runs MLflow / checkpoints.

Tout est ancré sur la racine du projet (PROJECT_ROOT), pour que le notebook (lancé depuis notebooks/)
et les scripts (lancés depuis la racine) utilisent la même base MLflow et les mêmes checkpoints.
"""

from __future__ import annotations

from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from torch import nn

from flowers_cnn.data import PROJECT_ROOT

TRACKING_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
EXPERIMENT_NAME = "flowers-cnn"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"


# --------------------------------------------------------------------------- MLflow

def setup_mlflow(experiment: str = EXPERIMENT_NAME) -> None:
    """Connecte MLflow à la base du projet et sélectionne (ou crée) l'expérience."""
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(experiment)


def make_run_key(model: str, finetune: str | None, split: str,
                 images_per_class: int | None, tag: str | None = None) -> str:
    """Clé unique d'un entraînement, ex. 'vgg16-full-resplit-k10' ou 'baseline-resplit-kall'.

    Sert de nom de run MLflow et de nom de dossier de checkpoints.
    tag : suffixe optionnel pour distinguer deux runs d'une même config avec d'autres hyperparamètres.
    """
    parts = [model] + ([finetune] if finetune not in (None, "none") else [])
    parts += [split, f"k{images_per_class}" if images_per_class else "kall"]
    if tag:
        parts.append(tag)
    return "-".join(parts)


def checkpoint_dir(run_key: str) -> Path:
    return CHECKPOINTS_DIR / run_key


def find_finished_run(run_key: str, experiment: str = EXPERIMENT_NAME):
    """Dernier run MLflow terminé (status FINISHED) portant cette clé, ou None."""
    setup_mlflow(experiment)
    runs = mlflow.search_runs(
        experiment_names=[experiment],
        filter_string=f"tags.run_key = '{run_key}' and attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
        output_format="list",
    )
    return runs[0] if runs else None


def get_run_history(run_id: str, metrics=("train_loss", "val_loss", "train_acc", "val_acc")) -> pd.DataFrame:
    """Historique par epoch des métriques d'un run (une ligne par epoch)."""
    client = mlflow.tracking.MlflowClient(TRACKING_URI)
    cols = {}
    for m in metrics:
        hist = client.get_metric_history(run_id, m)
        cols[m] = pd.Series({h.step: h.value for h in hist})
    return pd.DataFrame(cols).rename_axis("epoch")


# --------------------------------------------------------------------------- évaluation

@torch.no_grad()
def evaluate(model: nn.Module, loader, device, criterion: nn.Module | None = None,
             return_predictions: bool = False) -> dict:
    """Loss et accuracy moyennes sur un DataLoader (+ prédictions et labels si demandé)."""
    criterion = criterion or nn.CrossEntropyLoss()
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    all_preds, all_labels = [], []
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(x)
            loss = criterion(logits, y)
        preds = logits.argmax(dim=1)
        total_loss += loss.item() * y.size(0)
        correct += (preds == y).sum().item()
        n += y.size(0)
        if return_predictions:
            all_preds.append(preds.cpu())
            all_labels.append(y.cpu())
    out = {"loss": total_loss / n, "acc": correct / n}
    if return_predictions:
        out["preds"] = torch.cat(all_preds).numpy()
        out["labels"] = torch.cat(all_labels).numpy()
    return out


# --------------------------------------------------------------------------- modèles entraînés

def get_trained_model(model: str, finetune: str | None = None, split: str = "resplit",
                      images_per_class: int | None = None, tag: str | None = None,
                      device: str | torch.device = "cpu"):
    """Charge le meilleur checkpoint d'un entraînement terminé.

    Renvoie (modèle en mode eval, run MLflow) si le run existe, sinon affiche la commande
    à lancer et renvoie (None, None) — la cellule du notebook peut alors passer à la suite.
    """
    from flowers_cnn.models import build_model

    key = make_run_key(model, finetune, split, images_per_class, tag)
    run = find_finished_run(key)
    best = checkpoint_dir(key) / "best.pt"
    if run is None or not best.exists():
        cmd = f"uv run python -m flowers_cnn.train model={model}"
        if finetune not in (None, "none"):
            cmd += f" finetune={finetune}"
        if split != "resplit":
            cmd += f" data.split={split}"
        if images_per_class:
            cmd += f" data.images_per_class={images_per_class}"
        if tag:
            cmd += f" tag={tag}"
        print(f"[{key}] pas encore entraîné. Commande à lancer depuis la racine du projet :\n  {cmd}")
        return None, None

    ckpt = torch.load(best, map_location=device, weights_only=True)
    net = build_model(model, finetune=finetune if finetune != "none" else None,
                      pretrained=False, **ckpt.get("model_kwargs", {}))
    net.load_state_dict(ckpt["model_state"])
    return net.to(device).eval(), run


# =========================================================================== analyse des résultats

def runs_table(experiment: str = EXPERIMENT_NAME) -> pd.DataFrame:
    """Tableau de tous les runs terminés (un par clé, le plus récent) avec leurs métriques principales.

    k = images par classe (NaN = tout le train) ; n_epochs = nombre d'epochs effectuées ;
    time_per_epoch_s = train_time_s / n_epochs (la 1re epoch inclut le démarrage des workers).
    """
    setup_mlflow(experiment)
    df = mlflow.search_runs(experiment_names=[experiment], filter_string="attributes.status = 'FINISHED'",
                            order_by=["attributes.start_time DESC"])
    cols = {"tags.run_key": "run_key", "tags.model": "model", "tags.finetune": "finetune",
            "tags.split": "split", "params.data.images_per_class": "k",
            "params.n_train_images": "n_train_images", "params.n_params_total": "n_params_total",
            "params.n_params_trainable": "n_params_trainable", "metrics.test_acc": "test_acc",
            "metrics.best_val_acc": "best_val_acc", "metrics.best_epoch": "best_epoch",
            "metrics.train_time_s": "train_time_s", "run_id": "run_id"}
    df = df[list(cols)].rename(columns=cols).drop_duplicates("run_key")
    for c in ["k", "n_train_images", "n_params_total", "n_params_trainable"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    client = mlflow.tracking.MlflowClient(TRACKING_URI)
    df["n_epochs"] = [len(client.get_metric_history(r, "val_acc")) for r in df["run_id"]]
    df["time_per_epoch_s"] = df["train_time_s"] / df["n_epochs"]
    return df.sort_values(["split", "model", "finetune", "n_train_images"]).set_index("run_key")


def load_tensorboard_history(repo_id: str = "Lumia101/Flowers102-EfficientNet-B2") -> pd.DataFrame:
    """Historique par epoch (train/val loss et accuracy) lu dans les logs TensorBoard d'un dépôt Hugging Face.

    Même format que get_run_history (accuracy ramenée entre 0 et 1). Nécessite le package tensorboard.
    """
    import glob

    from huggingface_hub import snapshot_download
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    log_dir = snapshot_download(repo_id, allow_patterns="tensorboard_logs/*")
    tags = {"Loss/train": "train_loss", "Loss/val": "val_loss",
            "Accuracy/train": "train_acc", "Accuracy/val": "val_acc"}
    cols = {}
    for f in glob.glob(f"{log_dir}/tensorboard_logs/**/events*", recursive=True):
        ea = EventAccumulator(f)
        ea.Reload()
        for tag, name in tags.items():
            if tag in ea.Tags()["scalars"]:
                cols[name] = pd.Series({e.step: e.value for e in ea.Scalars(tag)})
    hist = pd.DataFrame(cols).rename_axis("epoch")
    hist[["train_acc", "val_acc"]] /= 100  # TensorBoard : accuracy en %
    return hist


def plot_learning_curves(runs: dict[str, str], extra: dict[str, pd.DataFrame] | None = None,
                         figsize=(15, 4.5), title: str | None = None):
    """Loss et accuracy par epoch (train en pointillés, validation en trait plein) pour plusieurs runs.

    runs  : {label affiché : run_key} (runs MLflow). L'étoile marque la meilleure epoch (modèle conservé).
    extra : {label affiché : historique} pour des courbes hors MLflow (ex. load_tensorboard_history()) ;
            l'étoile y marque l'epoch de meilleure accuracy de validation.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    histories = []
    for label, key in runs.items():
        run = find_finished_run(key)
        if run is None:
            print(f"[{key}] introuvable dans MLflow")
            continue
        histories.append((label, get_run_history(run.info.run_id), int(run.data.metrics["best_epoch"])))
    for label, hist in (extra or {}).items():
        histories.append((label, hist, int(hist["val_acc"].idxmax())))

    fig, axes = plt.subplots(1, 2, figsize=figsize)
    for i, (label, hist, best) in enumerate(histories):
        for ax, m in zip(axes, ["loss", "acc"]):
            ax.plot(hist.index, hist[f"train_{m}"], "--", color=f"C{i}", alpha=0.6)
            ax.plot(hist.index, hist[f"val_{m}"], "-", color=f"C{i}", label=label)
            ax.plot(best, hist.loc[best, f"val_{m}"], "*", color=f"C{i}", ms=13)
    for ax, t in zip(axes, ["Loss", "Accuracy"]):
        ax.set(title=t, xlabel="epoch")
        ax.grid(alpha=0.3)
    style = [Line2D([], [], color="gray", ls="--", label="train"),
             Line2D([], [], color="gray", ls="-", label="validation"),
             Line2D([], [], color="gray", marker="*", ls="", ms=11, label="meilleure epoch")]
    axes[0].legend(handles=style, loc="upper right")
    axes[1].legend(loc="lower right")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


_PRED_CACHE: dict = {}


def test_predictions(model: str, finetune: str | None = None, split: str = "resplit",
                     images_per_class: int | None = None, loader=None, device="cpu"):
    """Prédictions du meilleur checkpoint d'un run sur `loader` (mises en cache en mémoire).

    Renvoie {'loss', 'acc', 'preds', 'labels'}, ou None si le run n'existe pas.
    Le modèle est libéré après la prédiction (une seule copie sur le GPU à la fois).
    """
    key = make_run_key(model, finetune, split, images_per_class)
    if key not in _PRED_CACHE:
        net, _ = get_trained_model(model, finetune, split, images_per_class, device=device)
        if net is None:
            return None
        _PRED_CACHE[key] = evaluate(net, loader, device, return_predictions=True)
        del net
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return _PRED_CACHE[key]


def per_class_accuracy(preds, labels, class_names: list[str], train_labels) -> pd.DataFrame:
    """Accuracy de test par classe, avec le nombre d'images de la classe en test et en train."""
    df = pd.DataFrame({"label": labels, "correct": preds == labels})
    out = df.groupby("label").agg(n_test=("correct", "size"), acc=("correct", "mean"))
    out["n_train"] = pd.Series(train_labels).value_counts().reindex(out.index).fillna(0).astype(int)
    out.insert(0, "classe", [class_names[i] for i in out.index])
    return out


def binned_accuracy(per_class: pd.DataFrame, bins) -> pd.Series:
    """Accuracy (bonnes réponses / images de test) par tranche d'effectif d'entraînement."""
    cut = pd.cut(per_class["n_train"], bins=bins, include_lowest=True)
    g = per_class.assign(n_correct=per_class["acc"] * per_class["n_test"]).groupby(cut, observed=False)
    return g["n_correct"].sum() / g["n_test"].sum()


def train_count_bins(per_class: pd.DataFrame, n_bins: int = 4):
    """Bornes des tranches d'effectif (quantiles du nombre d'images d'entraînement par classe)."""
    return np.unique(np.quantile(per_class["n_train"], np.linspace(0, 1, n_bins + 1)))


def plot_acc_vs_train_count(per_class: dict[str, pd.DataFrame], n_bins: int = 4, figsize=(15, 4.5)):
    """À gauche : accuracy de chaque classe en fonction de son effectif d'entraînement (un point par classe).
    À droite : accuracy par tranche d'effectif (quartiles), pour chaque modèle."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=figsize)
    bins = train_count_bins(next(iter(per_class.values())), n_bins)
    width = 0.8 / len(per_class)
    for i, (label, pc) in enumerate(per_class.items()):
        axes[0].scatter(pc["n_train"], pc["acc"], s=15, alpha=0.6, color=f"C{i}", label=label)
        acc = binned_accuracy(pc, bins)
        axes[1].bar(np.arange(len(acc)) + i * width, acc.values, width=width, color=f"C{i}", label=label)
    axes[0].set(title="Accuracy par classe", xlabel="images de la classe dans le train",
                ylabel="accuracy test", ylim=(-0.05, 1.05))
    labels = [f"{int(lo)}–{int(hi)}" for lo, hi in zip(bins[:-1], bins[1:])]
    axes[1].set_xticks(np.arange(len(labels)) + width * (len(per_class) - 1) / 2, labels)
    axes[1].set(title="Accuracy par tranche d'effectif (quartiles)",
                xlabel="images de la classe dans le train", ylabel="accuracy test", ylim=(0, 1.05))
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[1].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


def plot_confusion_matrix(preds, labels, n_classes: int = 102, figsize=(8, 7)):
    """Matrice de confusion normalisée par ligne (proportion de chaque vraie classe)."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(labels, preds, labels=range(n_classes), normalize="true")
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set(title="Matrice de confusion (normalisée par vraie classe)", xlabel="classe prédite",
           ylabel="vraie classe")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    return fig


def top_confusions(preds, labels, class_names: list[str], n: int = 10) -> pd.DataFrame:
    """Les n couples (vraie classe -> classe prédite) les plus fréquents parmi les erreurs."""
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(labels, preds, labels=range(len(class_names)))
    n_test = cm.sum(axis=1)
    np.fill_diagonal(cm, 0)
    flat = np.argsort(cm.ravel())[::-1][:n]
    rows = []
    for i, j in zip(*np.unravel_index(flat, cm.shape)):
        rows.append({"vraie classe": f"{i} — {class_names[i]}", "prédite": f"{j} — {class_names[j]}",
                     "n erreurs": int(cm[i, j]), "images de test de la vraie classe": int(n_test[i])})
    return pd.DataFrame(rows)


def plot_train_size_curves(table: pd.DataFrame, figsize=(10, 5.5)):
    """Accuracy de test en fonction du nombre d'images d'entraînement (échelle log), une courbe par
    modèle × stratégie. Points ronds : k images par classe ; étoiles : tout le train (classes déséquilibrées)."""
    import matplotlib.pyplot as plt

    t = table[table["split"] == "resplit"]
    fig, ax = plt.subplots(figsize=figsize)
    for i, ((model, ft), g) in enumerate(t.groupby(["model", "finetune"], sort=False)):
        label = model if ft == "none" else f"{model} — {ft}"
        gk = g.dropna(subset=["k"]).sort_values("k")
        ax.plot(gk["n_train_images"], gk["test_acc"], "o-", color=f"C{i}", label=label)
        ga = g[g["k"].isna()]
        ax.plot(ga["n_train_images"], ga["test_acc"], "*", color=f"C{i}", ms=15)
    ks = sorted(t["k"].dropna().unique())
    ax.set_xscale("log")
    ax.set_xticks([102 * k for k in ks] + [t["n_train_images"].max()],
                  [f"k={int(k)}\n{102 * int(k)}" for k in ks] + [f"tout\n{int(t['n_train_images'].max())}"])
    ax.minorticks_off()
    ax.set(xlabel="images d'entraînement (k images par classe)", ylabel="accuracy test", ylim=(0, 1.02),
           title="Accuracy de test en fonction de la taille du train (★ = tout le train)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def plot_training_cost(table: pd.DataFrame, labels: dict[str, str], figsize=(15, 4)):
    """Barres : temps par epoch, nombre d'epochs et temps total pour les runs choisis.

    labels : {run_key : label affiché}.
    """
    import matplotlib.pyplot as plt

    t = table.loc[list(labels)].rename(index=labels)
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    for ax, (col, title) in zip(axes, [("time_per_epoch_s", "Temps moyen par epoch (s)"),
                                        ("n_epochs", "Nombre d'epochs (early stopping)"),
                                        ("train_time_s", "Temps total d'entraînement (s)")]):
        ax.bar(t.index, t[col], color=[f"C{i}" for i in range(len(t))])
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=30)
        for lbl in ax.get_xticklabels():
            lbl.set_ha("right")
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    return fig
