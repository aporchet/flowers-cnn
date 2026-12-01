"""Modèles : baseline codée à la main, ResNet-18 et VGG16 pré-entraînés (2 stratégies de fine-tuning),
EfficientNet-B2 de Hugging Face (Lumia101/Flowers102-EfficientNet-B2)."""

from __future__ import annotations

import pandas as pd
import torch
from torch import nn
from torchvision import models as tvm

NUM_CLASSES = 102
HF_REPO_ID = "Lumia101/Flowers102-EfficientNet-B2"


# --------------------------------------------------------------------------- baseline


class BaselineCNN(nn.Module):
    """CNN codé à la main : n blocs [Conv 3x3 -> ReLU -> MaxPool 2x2], puis un petit MLP.

    channels    : nombre de filtres de chaque bloc.
    pool_output : taille spatiale fixe (AdaptiveAvgPool) avant aplatissement, pour que le MLP
                  ne dépende pas de la résolution d'entrée et reste petit.
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        channels=(32, 64, 128),
        pool_output: int = 4,
        hidden: int = 256,
        dropout: float = 0.5,
    ):
        super().__init__()
        blocks, in_ch = [], 3
        for out_ch in channels:
            blocks += [
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2),
            ]
            in_ch = out_ch
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(pool_output)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_ch * pool_output * pool_output, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


# --------------------------------------------------------------------------- modèles pré-entraînés


def build_resnet18(
    num_classes: int = NUM_CLASSES, pretrained: bool = True
) -> nn.Module:
    """ResNet-18 ImageNet ; la tête (fc, une couche linéaire 512 -> 1000) est remplacée par 512 -> 102."""
    weights = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = tvm.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_vgg16(num_classes: int = NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    """VGG16 ImageNet ; la tête est le MLP `classifier` (4096 -> 4096 -> 1000), dont la dernière
    couche est remplacée par 4096 -> 102."""
    weights = tvm.VGG16_Weights.IMAGENET1K_V1 if pretrained else None
    model = tvm.vgg16(weights=weights)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    return model


# nom du sous-module qui constitue la "tête" de chaque modèle
HEAD_MODULE = {
    "baseline": "classifier",
    "resnet18": "fc",
    "vgg16": "classifier",
    "efficientnet_hf": "classifier",
}


def apply_finetune_strategy(
    model: nn.Module, model_name: str, strategy: str
) -> nn.Module:
    """Stratégie de fine-tuning.

    'head' : backbone gelé, seule la tête est entraînée.
    'full' : toutes les couches sont entraînées (initialisation avec les poids pré-entraînés).
    """
    if strategy == "full":
        for p in model.parameters():
            p.requires_grad = True
    elif strategy == "head":
        for p in model.parameters():
            p.requires_grad = False
        for p in getattr(model, HEAD_MODULE[model_name]).parameters():
            p.requires_grad = True
    else:
        raise ValueError(
            f"stratégie inconnue : {strategy!r} (attendu : 'head' ou 'full')"
        )
    return model


def set_train_mode(model: nn.Module) -> nn.Module:
    """model.train(), mais les BatchNorm dont les paramètres sont gelés restent en mode eval :
    sinon leurs statistiques (running mean/var) seraient modifiées alors que le backbone est censé être figé."""
    model.train()
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm) and not any(
            p.requires_grad for p in m.parameters()
        ):
            m.eval()
    return model


# --------------------------------------------------------------------------- modèle Hugging Face


def load_hf_efficientnet() -> nn.Module:
    """EfficientNet-B2 fine-tuné sur Oxford Flowers 102 (Lumia101/Flowers102-EfficientNet-B2).

    Le dépôt ne contient pas de config.json : `timm.create_model("hf-hub:...")` échoue.
    Les noms des poids correspondent à l'EfficientNet-B2 de torchvision : on construit donc cette
    architecture (tête remplacée par 1408 -> 102) puis on charge `model.safetensors` en mode strict.
    """
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    model = tvm.efficientnet_b2(weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, NUM_CLASSES)
    state_dict = load_file(hf_hub_download(HF_REPO_ID, "model.safetensors"))
    model.load_state_dict(state_dict, strict=True)
    return model


# --------------------------------------------------------------------------- fabrique (utilisée par train.py / Hydra)


def build_model(
    name: str,
    finetune: str | None = None,
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    **baseline_kwargs,
) -> nn.Module:
    """Construit un modèle à partir de son nom.

    name     : 'baseline' | 'resnet18' | 'vgg16' | 'efficientnet_hf'
    finetune : 'head' | 'full' pour resnet18 / vgg16 ; ignoré sinon.
    baseline_kwargs : hyperparamètres de BaselineCNN (channels, pool_output, hidden, dropout).
    """
    if name == "baseline":
        return BaselineCNN(num_classes=num_classes, **baseline_kwargs)
    if name == "efficientnet_hf":
        return load_hf_efficientnet()
    builders = {"resnet18": build_resnet18, "vgg16": build_vgg16}
    if name not in builders:
        raise ValueError(f"modèle inconnu : {name!r}")
    if finetune is None:
        raise ValueError(f"{name} nécessite finetune='head' ou 'full'")
    model = builders[name](num_classes=num_classes, pretrained=pretrained)
    return apply_finetune_strategy(model, name, finetune)


# --------------------------------------------------------------------------- inspection


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Nombre de paramètres total et entraînables."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "entrainables": trainable}


def feature_map_shapes(
    model: nn.Module,
    input_size=(1, 3, 224, 224),
    layer_types=(nn.Conv2d, nn.MaxPool2d, nn.AdaptiveAvgPool2d, nn.Linear),
) -> pd.DataFrame:
    """Forme de la sortie de chaque couche (via des forward hooks), sur une entrée factice."""
    rows, hooks = [], []
    for name, module in model.named_modules():
        if isinstance(module, layer_types):
            hooks.append(
                module.register_forward_hook(
                    lambda m, i, o, name=name: rows.append(
                        {
                            "couche": name,
                            "type": type(m).__name__,
                            "sortie": tuple(o.shape[1:]),
                            "paramètres": sum(p.numel() for p in m.parameters()),
                        }
                    )
                )
            )
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(input_size, device=device))
    model.train(was_training)
    for h in hooks:
        h.remove()
    return pd.DataFrame(rows)


def compare_parameters(models_dict: dict[str, nn.Module]) -> pd.DataFrame:
    """Tableau comparatif total / entraînables pour plusieurs modèles."""
    return pd.DataFrame({k: count_parameters(m) for k, m in models_dict.items()}).T
