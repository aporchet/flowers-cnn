"""Données Oxford Flowers 102 : chargement, split, sous-échantillonnage, prétraitement, DataLoaders et affichage.

Format des parquet (dpdl-benchmark/oxford_flowers102) :
    image : struct<bytes: binary, path: string>
    label : int64
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models as tvm_weights
from torchvision import transforms as T

# --------------------------------------------------------------------------- chemins & constantes

PROJECT_ROOT = (
    Path(__file__).resolve().parents[2]
)  # src/flowers_cnn/data.py -> racine du projet
RAW_DIR = PROJECT_ROOT / "data" / "raw"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"

OFFICIAL_FILES = {
    "train": "train-*.parquet",
    "validation": "validation-*.parquet",
    "test": "test-*.parquet",
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
NUM_CLASSES = 102


# --------------------------------------------------------------------------- chargement


def load_official_split(split: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Charge un split officiel ('train', 'validation' ou 'test') en DataFrame.

    Colonnes renvoyées : image_bytes (bytes), label (int), source_split (str).
    Les images restent encodées (JPEG) : elles ne sont décodées qu'à la lecture par le Dataset.
    """
    files = sorted(Path(raw_dir).glob(OFFICIAL_FILES[split]))
    if not files:
        raise FileNotFoundError(
            f"Aucun fichier '{OFFICIAL_FILES[split]}' dans {raw_dir}"
        )
    df = pd.concat([pq.read_table(f).to_pandas() for f in files], ignore_index=True)
    return pd.DataFrame(
        {
            "image_bytes": df["image"].map(lambda d: d["bytes"]),
            "label": df["label"].astype(int),
            "source_split": split,
        }
    )


def load_all_official(raw_dir: Path = RAW_DIR) -> dict[str, pd.DataFrame]:
    """Charge les trois splits officiels : {'train': df, 'validation': df, 'test': df}."""
    return {s: load_official_split(s, raw_dir) for s in OFFICIAL_FILES}


def load_class_names(raw_dir: Path = RAW_DIR) -> list[str]:
    """Noms des classes lus dans les métadonnées Hugging Face du parquet.

    Si les noms ne sont pas présents, renvoie les indices sous forme de chaînes.
    """
    f = sorted(Path(raw_dir).glob(OFFICIAL_FILES["train"]))[0]
    meta = pq.read_schema(f).metadata or {}
    try:
        info = json.loads(meta[b"huggingface"])
        return list(info["info"]["features"]["label"]["names"])
    except (KeyError, json.JSONDecodeError, TypeError):
        return [str(i) for i in range(NUM_CLASSES)]


# --------------------------------------------------------------------------- nouveau split 70/15/15


def make_new_split(
    dfs: dict[str, pd.DataFrame],
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Fusionne les splits officiels puis refait un split train/validation/test stratifié par classe."""
    assert abs(sum(ratios) - 1.0) < 1e-6, "Les proportions doivent sommer à 1"
    full = pd.concat([dfs[s] for s in OFFICIAL_FILES], ignore_index=True)
    full["global_idx"] = np.arange(len(full))

    train_r, val_r, test_r = ratios
    train_df, rest_df = train_test_split(
        full, train_size=train_r, stratify=full["label"], random_state=seed
    )
    val_df, test_df = train_test_split(
        rest_df,
        train_size=val_r / (val_r + test_r),
        stratify=rest_df["label"],
        random_state=seed,
    )
    return {
        k: v.reset_index(drop=True)
        for k, v in {"train": train_df, "validation": val_df, "test": test_df}.items()
    }


def save_split_indices(
    split: dict[str, pd.DataFrame], name: str = "resplit_70_15_15"
) -> Path:
    """Sauvegarde les indices globaux de chaque partie du split (pour réutiliser exactement le même)."""
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    path = SPLITS_DIR / f"{name}.json"
    path.write_text(json.dumps({k: v["global_idx"].tolist() for k, v in split.items()}))
    return path


def load_new_split(
    dfs: dict[str, pd.DataFrame],
    name: str = "resplit_70_15_15",
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Recharge le nouveau split depuis data/splits/ s'il existe, sinon le crée et le sauvegarde."""
    path = SPLITS_DIR / f"{name}.json"
    if not path.exists():
        split = make_new_split(dfs, ratios, seed)
        save_split_indices(split, name)
        return split
    full = pd.concat([dfs[s] for s in OFFICIAL_FILES], ignore_index=True)
    full["global_idx"] = np.arange(len(full))
    idx = json.loads(path.read_text())
    return {k: full.iloc[v].reset_index(drop=True) for k, v in idx.items()}


# --------------------------------------------------------------------------- sous-ensembles à k images / classe


def subsample_per_class(df: pd.DataFrame, k: int, seed: int = 42) -> pd.DataFrame:
    """Garde k images par classe (tirage aléatoire reproductible)."""
    min_count = df["label"].value_counts().min()
    if k > min_count:
        raise ValueError(
            f"k={k} > nombre d'images de la plus petite classe ({min_count})"
        )
    return (
        df.groupby("label", group_keys=False)
        .sample(n=k, random_state=seed)
        .reset_index(drop=True)
    )


# --------------------------------------------------------------------------- prétraitement


def get_transforms(train: bool, img_size: int = 224) -> T.Compose:
    """Transforms pour la baseline, ResNet-18 et VGG16 (normalisation ImageNet).

    train=True  : RandomResizedCrop + RandomHorizontalFlip
    train=False : Resize + CenterCrop
    """
    if train:
        aug = [T.RandomResizedCrop(img_size), T.RandomHorizontalFlip()]
    else:
        aug = [T.Resize(int(img_size * 256 / 224)), T.CenterCrop(img_size)]
    return T.Compose([*aug, T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def get_hf_transforms():
    """Transforms d'évaluation de l'EfficientNet-B2 de torchvision (architecture du modèle Hugging Face) :
    Resize + CenterCrop à la résolution native de B2, interpolation bicubique, normalisation ImageNet.

    La fiche du modèle HF ne précise pas le prétraitement utilisé à l'entraînement : ceci est
    le prétraitement standard associé à l'architecture.
    """
    return tvm_weights.EfficientNet_B2_Weights.IMAGENET1K_V1.transforms()


# --------------------------------------------------------------------------- Dataset & DataLoaders


class FlowersDataset(Dataset):
    """Dataset PyTorch : décode les images JPEG à la volée."""

    def __init__(self, df: pd.DataFrame, transform=None):
        self.images = df["image_bytes"].tolist()
        self.labels = df["label"].tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):
        img = Image.open(io.BytesIO(self.images[i])).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[i]


def get_split_dfs(split: str = "resplit", seed: int = 42) -> dict[str, pd.DataFrame]:
    """Renvoie les DataFrames train/validation/test pour split='official' ou split='resplit' (70/15/15)."""
    dfs = load_all_official()
    if split == "official":
        return dfs
    if split == "resplit":
        return load_new_split(dfs, seed=seed)
    raise ValueError(f"split inconnu : {split!r} (attendu : 'official' ou 'resplit')")


def make_dataloaders(
    split: str = "resplit",
    images_per_class: int | None = None,
    batch_size: int = 32,
    img_size: int = 224,
    num_workers: int = 0,
    seed: int = 42,
    train_transform=None,
    eval_transform=None,
) -> dict[str, DataLoader]:
    """DataLoaders train/validation/test.

    images_per_class : si renseigné, le train est réduit à k images par classe (val/test inchangés).
    train_transform / eval_transform : par défaut get_transforms(...) ; à remplacer pour le modèle timm.
    num_workers : sous Windows, > 0 nécessite que le script soit protégé par `if __name__ == "__main__":`.
    """
    dfs = get_split_dfs(split, seed)
    if images_per_class is not None:
        dfs["train"] = subsample_per_class(dfs["train"], images_per_class, seed)

    train_tf = train_transform or get_transforms(train=True, img_size=img_size)
    eval_tf = eval_transform or get_transforms(train=False, img_size=img_size)

    g = torch.Generator().manual_seed(seed)
    pin = torch.cuda.is_available()
    return {
        "train": DataLoader(
            FlowersDataset(dfs["train"], train_tf),
            batch_size=batch_size,
            shuffle=True,
            generator=g,
            num_workers=num_workers,
            pin_memory=pin,
        ),
        "validation": DataLoader(
            FlowersDataset(dfs["validation"], eval_tf),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin,
        ),
        "test": DataLoader(
            FlowersDataset(dfs["test"], eval_tf),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin,
        ),
    }


# --------------------------------------------------------------------------- affichage


def dataset_summary(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Tableau : nombre d'images, nombre de classes, min / max d'images par classe, pour chaque split."""
    rows = []
    for name, df in dfs.items():
        counts = df["label"].value_counts()
        rows.append(
            {
                "split": name,
                "n_images": len(df),
                "n_classes": counts.size,
                "min_par_classe": counts.min(),
                "max_par_classe": counts.max(),
            }
        )
    return pd.DataFrame(rows).set_index("split")


def image_sizes(df: pd.DataFrame) -> pd.DataFrame:
    """Largeur, hauteur et ratio de chaque image (lecture de l'en-tête uniquement)."""
    sizes = [Image.open(io.BytesIO(b)).size for b in df["image_bytes"]]
    out = pd.DataFrame(sizes, columns=["width", "height"])
    out["ratio"] = out["width"] / out["height"]
    return out


def plot_dataset_overview(dfs: dict[str, pd.DataFrame], figsize=(16, 8)):
    """Figure de synthèse : distribution des classes par split + distribution des tailles / ratios."""
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 3)

    ax = fig.add_subplot(gs[0, :])
    for name, df in dfs.items():
        counts = df["label"].value_counts().sort_index()
        ax.plot(counts.index, counts.values, marker=".", label=f"{name} (n={len(df)})")
    ax.set(
        title="Nombre d'images par classe", xlabel="classe", ylabel="nombre d'images"
    )
    ax.legend()

    sizes = pd.concat([image_sizes(df) for df in dfs.values()], ignore_index=True)
    for j, (col, title) in enumerate(
        [
            ("width", "Largeur (px)"),
            ("height", "Hauteur (px)"),
            ("ratio", "Ratio largeur / hauteur"),
        ]
    ):
        ax = fig.add_subplot(gs[1, j])
        ax.hist(sizes[col], bins=40)
        ax.set(title=title, ylabel="nombre d'images")

    fig.tight_layout()
    return fig


def show_examples(
    df: pd.DataFrame,
    class_names: list[str],
    n: int = 16,
    ncols: int = 8,
    seed: int = 42,
    figsize=(16, 5),
):
    """Grille d'images tirées au hasard avec leur label."""
    sample = df.sample(n=n, random_state=seed)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    for ax, (_, row) in zip(np.ravel(axes), sample.iterrows()):
        ax.imshow(Image.open(io.BytesIO(row["image_bytes"])).convert("RGB"))
        ax.set_title(f"{row['label']} — {class_names[row['label']]}", fontsize=8)
        ax.axis("off")
    for ax in np.ravel(axes)[n:]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def denormalize(x: torch.Tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> np.ndarray:
    """Tenseur normalisé (C, H, W) -> image numpy (H, W, C) dans [0, 1], pour l'affichage."""
    mean = torch.tensor(mean).view(3, 1, 1)
    std = torch.tensor(std).view(3, 1, 1)
    return (x.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def show_augmentations(
    df: pd.DataFrame, idx: int = 0, n: int = 8, img_size: int = 224, figsize=(16, 3)
):
    """Image originale puis n tirages de l'augmentation d'entraînement."""
    img = Image.open(io.BytesIO(df["image_bytes"].iloc[idx])).convert("RGB")
    tf = get_transforms(train=True, img_size=img_size)
    fig, axes = plt.subplots(1, n + 1, figsize=figsize)
    axes[0].imshow(img)
    axes[0].set_title("originale", fontsize=9)
    for ax in axes[1:]:
        ax.imshow(denormalize(tf(img)))
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    return fig
