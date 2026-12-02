"""
Linha de base: extratores pré-treinados congelados na base pediátrica de
Kermany et al. (2018).

Fluxo: radiografia -> extrator congelado -> vetor de características ->
regressão logística ou MLP. Classes: normal, bacteriana e viral. Usa a
partição original da base (treino e teste).
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision.models as tvm
import torchvision.transforms as T
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

DATA_ROOT = "/content/chest_xray"
EXTRATORES = ["vgg19", "mobilenet_v3_large", "convnext_tiny", "dinov2_vits14"]
CLASSES = ["normal", "bacteria", "virus"]
IMG_EXT = {".jpeg", ".jpg", ".png"}
SEED = 42

device = "cuda" if torch.cuda.is_available() else "cpu"


def baixar_base():
    """Baixa a base do Kaggle (paultimothymooney/chest-xray-pneumonia)."""
    import shutil
    import kagglehub
    if not os.path.exists(DATA_ROOT):
        cache = kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia")
        shutil.copytree(f"{cache}/chest_xray", DATA_ROOT, dirs_exist_ok=True)


def collect_files(root):
    rows = []
    for p in Path(root).rglob("*"):
        parts = [x.lower() for x in p.parts]
        # Ignora a subpasta duplicada chest_xray/chest_xray e a pasta __MACOSX.
        if parts.count("chest_xray") > 1 or "__macosx" in parts:
            continue
        if p.suffix.lower() not in IMG_EXT:
            continue
        name = p.name.lower()
        if "normal" in " ".join(parts):
            label = "normal"
        elif "bacteria" in name:
            label = "bacteria"
        elif "virus" in name:
            label = "virus"
        else:
            continue
        # Partição oficial; as 16 imagens da pasta "val" são incorporadas ao treino.
        split = "test" if "test" in parts else "train"
        rows.append((str(p), label, split))
    df = pd.DataFrame(rows, columns=["path", "label", "split"])
    print(df.groupby(["split", "label"]).size().unstack(fill_value=0))
    return df


def build_extractor(name, device):
    if name == "vgg19":
        m = tvm.vgg19(weights=tvm.VGG19_Weights.IMAGENET1K_V1)
        m.classifier = m.classifier[:-1]            # d = 4096
    elif name == "mobilenet_v3_large":
        m = tvm.mobilenet_v3_large(weights=tvm.MobileNet_V3_Large_Weights.IMAGENET1K_V1)
        m.classifier = torch.nn.Identity()          # d = 960
    elif name == "convnext_tiny":
        m = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        m.classifier[-1] = torch.nn.Identity()      # d = 768
    elif name == "dinov2_vits14":
        m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")   # d = 384
    else:
        raise ValueError(f"extrator desconhecido: {name}")
    m.eval().to(device)
    for p in m.parameters():
        p.requires_grad = False                     # extrator congelado
    return m


def extract(df, name, batch_size=32):
    tf = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    class DS(Dataset):
        def __len__(self):
            return len(df)

        def __getitem__(self, i):
            return tf(Image.open(df.path.iloc[i]).convert("RGB"))

    model = build_extractor(name, device)
    feats = []
    with torch.no_grad():
        for x in DataLoader(DS(), batch_size=batch_size, num_workers=2):
            feats.append(model(x.to(device)).float().cpu().numpy())
    return np.concatenate(feats)


def avaliar(X, df, name):
    tr, te = (df.split == "train").values, (df.split == "test").values
    sc = StandardScaler().fit(X[tr])                 # padronização ajustada só no treino
    Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
    idx = {c: i for i, c in enumerate(CLASSES)}
    ytr = df.label[tr].map(idx).values
    yte = df.label[te].map(idx).values
    cabecas = {
        "logreg": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "mlp": MLPClassifier(hidden_layer_sizes=(256,), early_stopping=True,
                             max_iter=300, random_state=SEED),
    }
    out = []
    for cname, clf in cabecas.items():
        pred = clf.fit(Xtr, ytr).predict(Xte)
        out.append(dict(
            extrator=name, cabeca=cname, dim=X.shape[1],
            acuracia=round(accuracy_score(yte, pred), 4),
            f1_macro=round(f1_score(yte, pred, average="macro"), 4),
        ))
        print(f"\n[{name} + {cname}] Matriz de confusão (ordem {CLASSES}):")
        print(confusion_matrix(yte, pred, labels=list(range(len(CLASSES)))))
    return out


if __name__ == "__main__":
    baixar_base()
    df = collect_files(DATA_ROOT)
    resultados = []
    for nome in EXTRATORES:
        arquivo = f"feats_{nome}.npy"
        X = np.load(arquivo) if os.path.exists(arquivo) else extract(df, nome)
        np.save(arquivo, X)
        resultados += avaliar(X, df, nome)
    tab = pd.DataFrame(resultados)
    print(tab)
    tab.to_csv("resultados_benchmark.csv", index=False)
