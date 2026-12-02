"""Interprétabilité : cartes de saillance (hooks codés à la main), Grad-CAM (pytorch-grad-cam), probing.

Toutes les analyses portent sur des images qu'aucun des 6 modèles n'a vues à l'entraînement :
celles qui sont à la fois dans le test du nouveau split (modèles entraînés sur `resplit`) et dans
le test officiel (modèle Hugging Face entraîné sur le train officiel).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from flowers_cnn import data as D
from flowers_cnn import evaluation as E
from flowers_cnn import models as M

# --------------------------------------------------------------------------- données

def unseen_and_probe_dfs(probe_k: int = 10, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(images vues par aucun modèle, données d'entraînement des probes).

    - vues par aucun : test du nouveau split ∩ test officiel ;
    - probes : k images par classe tirées dans le train du nouveau split.
    """
    official = D.load_all_official(cache=True)
    n_before_test = len(official["train"]) + len(official["validation"])
    new = D.load_new_split(official, seed=seed)
    test = new["test"]
    unseen = test[test["global_idx"] >= n_before_test].reset_index(drop=True)
    probe_train = D.subsample_per_class(new["train"], probe_k, seed=seed)
    return unseen, probe_train


def make_loader(df: pd.DataFrame, batch_size: int = 64) -> DataLoader:
    """DataLoader d'évaluation (prétraitement commun à tous les modèles, sans augmentation)."""
    return DataLoader(D.FlowersDataset(df, D.get_transforms(train=False)), batch_size=batch_size,
                      shuffle=False, num_workers=0)


# --------------------------------------------------------------------------- modèles

def prepare_for_interpretation(model: nn.Module) -> nn.Module:
    """Mode eval, activations non modifiées en place (sinon les hooks lisent des tenseurs écrasés),
    et gradients activés partout : en stratégie 'head', le backbone gelé ne propagerait aucun
    gradient vers les couches internes dont Grad-CAM a besoin (on n'entraîne rien ici)."""
    model.eval()
    for m in model.modules():
        if hasattr(m, "inplace"):
            m.inplace = False
    for p in model.parameters():
        p.requires_grad_(True)
    return model


def load_models(spec: dict[str, tuple[str, str | None]], device) -> dict[str, nn.Module]:
    """Charge les modèles {label: (nom, finetune)} : runs `resplit` sur tout le train, ou le modèle HF."""
    out = {}
    for label, (name, ft) in spec.items():
        if name == "efficientnet_hf":
            model = M.load_hf_efficientnet()
        else:
            model, _ = E.get_trained_model(name, ft, "resplit", device=device)
            if model is None:
                continue
        out[label] = prepare_for_interpretation(model.to(device))
    return out


@torch.no_grad()
def predict_all(models: dict[str, nn.Module], loader: DataLoader, device) -> pd.DataFrame:
    """Classe prédite par chaque modèle pour chaque image (une colonne par modèle + 'label')."""
    preds = {name: [] for name in models}
    labels = []
    for x, y in loader:
        x = x.to(device)
        for name, model in models.items():
            preds[name].append(model(x).argmax(1).cpu())
        labels.append(y)
    out = pd.DataFrame({name: torch.cat(p).numpy() for name, p in preds.items()})
    out["label"] = torch.cat(labels).numpy()
    return out


def select_images(preds: pd.DataFrame, n_ok: int = 2, n_ko: int = 2, seed: int = 42) -> list[int]:
    """Indices de n_ok images bien classées par tous les modèles et n_ko images où au moins un
    modèle se trompe (classes toutes différentes, tirage reproductible)."""
    models = [c for c in preds.columns if c != "label"]
    n_wrong = (preds[models].values != preds["label"].values[:, None]).sum(axis=1)
    rng = np.random.default_rng(seed)
    chosen, classes = [], set()
    for pool, n in [(np.flatnonzero(n_wrong == 0), n_ok), (np.flatnonzero(n_wrong > 0), n_ko)]:
        picked = 0
        for i in rng.permutation(pool):
            if preds.loc[i, "label"] not in classes:
                chosen.append(int(i))
                classes.add(preds.loc[i, "label"])
                picked += 1
            if picked == n:
                break
    return chosen


# --------------------------------------------------------------------------- saillance (hooks)

def first_conv(model: nn.Module) -> nn.Conv2d:
    return next(m for m in model.modules() if isinstance(m, nn.Conv2d))


def saliency_maps(model: nn.Module, x: torch.Tensor, targets: torch.Tensor | None = None) -> np.ndarray:
    """Carte de saillance (gradient du score de la classe cible par rapport aux pixels), récupérée
    avec des hooks : un forward pre-hook sur la première convolution enregistre un hook sur son
    tenseur d'entrée (l'image), qui capture le gradient pendant la rétropropagation.

    targets : classes cibles (par défaut la classe prédite). Renvoie (B, H, W) normalisé dans [0, 1]
    image par image (maximum de |gradient| sur les 3 canaux).
    """
    store = {}

    def pre_hook(module, inputs):
        inputs[0].register_hook(lambda grad: store.__setitem__("grad", grad.detach()))

    handle = first_conv(model).register_forward_pre_hook(pre_hook)
    try:
        x = x.clone().requires_grad_(True)  # nécessaire pour que le gradient remonte jusqu'à l'image
        model.zero_grad(set_to_none=True)
        logits = model(x)
        if targets is None:
            targets = logits.argmax(1)
        logits.gather(1, targets.view(-1, 1)).sum().backward()
    finally:
        handle.remove()
    sal = store["grad"].abs().amax(dim=1)
    sal = sal / sal.flatten(1).amax(1).clamp_min(1e-12).view(-1, 1, 1)
    return sal.cpu().numpy()


# --------------------------------------------------------------------------- Grad-CAM

def gradcam_target_layer(model: nn.Module, name: str) -> nn.Module:
    """Couche cible de Grad-CAM : sortie du dernier bloc convolutif de chaque modèle.

    baseline : dernier MaxPool (28 × 28) ; ResNet-18 : layer4 (7 × 7) ;
    VGG16 : dernier MaxPool (7 × 7) ; EfficientNet-B2 : dernier bloc de `features` (7 × 7).
    """
    if name == "resnet18":
        return model.layer4[-1]
    return model.features[-1]


def gradcam_maps(model: nn.Module, name: str, x: torch.Tensor,
                 targets: torch.Tensor | None = None) -> np.ndarray:
    """Cartes Grad-CAM (B, H, W) dans [0, 1] pour la classe cible (par défaut la classe prédite)."""
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    if targets is None:
        with torch.no_grad():
            targets = model(x).argmax(1)
    with GradCAM(model=model, target_layers=[gradcam_target_layer(model, name)]) as cam:
        return cam(input_tensor=x, targets=[ClassifierOutputTarget(int(t)) for t in targets])


# --------------------------------------------------------------------------- affichage

def plot_map_grid(x: torch.Tensor, maps: dict[str, np.ndarray], preds: pd.DataFrame,
                  class_names: list[str], overlay: bool, title: str, figsize=None):
    """Grille : une ligne par image, colonne 0 = image originale, puis une colonne par modèle.

    overlay=False : carte seule (saillance) ; True : carte superposée à l'image (Grad-CAM).
    Titre de chaque carte : classe prédite (vert = correcte, rouge = erreur).
    """
    images = np.stack([D.denormalize(img) for img in x])
    n_img, n_models = len(images), len(maps)
    fig, axes = plt.subplots(n_img, n_models + 1, figsize=figsize or (2.3 * (n_models + 1), 2.5 * n_img))
    axes = np.atleast_2d(axes)
    for r in range(n_img):
        true = int(preds["label"].iloc[r])
        axes[r, 0].imshow(images[r])
        axes[r, 0].set_title(f"vraie : {class_names[true]}", fontsize=8)
        for c, (name, m) in enumerate(maps.items(), start=1):
            ax = axes[r, c]
            if overlay:
                ax.imshow(images[r])
                ax.imshow(m[r], cmap="jet", alpha=0.45, vmin=0, vmax=1)
            else:
                ax.imshow(m[r], cmap="hot", vmin=0, vmax=1)
            pred = int(preds[name].iloc[r])
            ax.set_title(("" if r else f"{name}\n") + f"→ {class_names[pred]}", fontsize=8,
                         color="green" if pred == true else "red")
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- probing

def probe_layers(model: nn.Module, name: str) -> dict[str, nn.Module]:
    """Couches dont on extrait les représentations : sortie de chaque grand bloc
    (+ couches cachées de la tête quand elle en a)."""
    if name == "baseline":
        f = model.features
        return {"bloc 1": f[2], "bloc 2": f[5], "bloc 3": f[8], "tête (256)": model.classifier[2]}
    if name == "resnet18":
        return {f"layer{i}": getattr(model, f"layer{i}") for i in range(1, 5)}
    if name == "vgg16":
        f = model.features
        layers = {f"bloc {i + 1}": f[j] for i, j in enumerate([4, 9, 16, 23, 30])}
        layers.update({"tête fc1": model.classifier[1], "tête fc2": model.classifier[4]})
        return layers
    if name == "efficientnet_hf":
        return {f"features.{i}": model.features[i] for i in range(1, len(model.features))}
    raise ValueError(name)


@torch.no_grad()
def extract_features(model: nn.Module, layers: dict[str, nn.Module], loader: DataLoader,
                     device) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Représentations de chaque couche (feature maps moyennées spatialement -> vecteur) + labels."""
    feats = {k: [] for k in layers}
    current = {}
    handles = [m.register_forward_hook(lambda mod, inp, out, k=k: current.__setitem__(k, out))
               for k, m in layers.items()]
    labels = []
    try:
        for x, y in loader:
            model(x.to(device))
            for k in layers:
                out = current[k]
                if out.dim() == 4:
                    out = out.mean(dim=(2, 3))
                feats[k].append(out.float().cpu())
            labels.append(y)
    finally:
        for h in handles:
            h.remove()
    return {k: torch.cat(v).numpy() for k, v in feats.items()}, torch.cat(labels).numpy()


def probing_curve(model: nn.Module, name: str, train_loader: DataLoader, test_loader: DataLoader,
                  device, max_iter: int = 1000) -> pd.DataFrame:
    """Accuracy de test d'une régression logistique entraînée sur les représentations de chaque couche."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    layers = probe_layers(model, name)
    f_tr, y_tr = extract_features(model, layers, train_loader, device)
    f_te, y_te = extract_features(model, layers, test_loader, device)
    rows = []
    for i, k in enumerate(layers):
        probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=max_iter))
        probe.fit(f_tr[k], y_tr)
        rows.append({"couche": k, "profondeur relative": (i + 1) / len(layers),
                     "dimension": f_tr[k].shape[1], "probe_acc": probe.score(f_te[k], y_te)})
    return pd.DataFrame(rows)


def plot_probing(curves: dict[str, pd.DataFrame], model_acc: dict[str, float] | None = None,
                 figsize=(11, 5.5)):
    """Accuracy du probe en fonction de la profondeur relative de la couche, une courbe par modèle.
    Les tirets horizontaux indiquent l'accuracy du modèle complet sur les mêmes images."""
    fig, ax = plt.subplots(figsize=figsize)
    for i, (label, df) in enumerate(curves.items()):
        ax.plot(df["profondeur relative"], df["probe_acc"], "o-", color=f"C{i}", label=label)
        if model_acc and label in model_acc:
            ax.axhline(model_acc[label], color=f"C{i}", ls=":", alpha=0.7)
    ax.set(xlabel="profondeur relative de la couche (0 = entrée, 1 = dernière couche sondée)",
           ylabel="accuracy du probe (images vues par aucun modèle)", ylim=(0, 1.02),
           title="Probing linéaire par couche (pointillés : accuracy du modèle complet)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


@torch.no_grad()
def gradcam_layer_table(models: dict[str, nn.Module], spec: dict[str, tuple[str, str | None]],
                        device) -> pd.DataFrame:
    """Couche cible de Grad-CAM de chaque modèle et taille de sa sortie (résolution de la carte)."""
    rows = {}
    for label, model in models.items():
        layer = gradcam_target_layer(model, spec[label][0])
        out = {}
        h = layer.register_forward_hook(lambda m, i, o: out.__setitem__("shape", tuple(o.shape[1:])))
        model(torch.zeros(1, 3, 224, 224, device=device))
        h.remove()
        rows[label] = {"couche": type(layer).__name__, "sortie (C, H, W)": out["shape"]}
    return pd.DataFrame(rows).T
