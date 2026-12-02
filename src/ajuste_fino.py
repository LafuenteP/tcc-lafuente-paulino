"""
Ajuste fino parcial de extratores pré-treinados na base pediátrica de
Kermany et al. (2018): RAD-DINO e DINOv2 (ViT-S/14).

Protocolo:
  - validação separada do treino oficial, sem misturar pacientes;
  - época escolhida pelo F1-macro na validação;
  - conjunto de teste avaliado uma única vez por semente, na melhor época.

Para cada semente, grava as probabilidades de validação e de teste em
probs_<modelo>_ft_seed<semente>.npz, usadas por rejeicao.py.

Uso:
    python ajuste_fino.py --modelo rad-dino --sementes 42 43 44
    python ajuste_fino.py --modelo dinov2   --sementes 42 43 44
"""
import argparse
import copy
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset

DATA_ROOT = "/content/chest_xray"
IMG_EXT = {".jpeg", ".jpg", ".png"}
CLASSES = ["normal", "bacteria", "virus"]
IDX = {c: i for i, c in enumerate(CLASSES)}
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
device = "cuda" if torch.cuda.is_available() else "cpu"

TF_TREINO = T.Compose([
    T.Resize((256, 256)), T.RandomResizedCrop(224, scale=(0.9, 1.0)),
    T.RandomRotation(5), T.RandomHorizontalFlip(), T.ColorJitter(0.2, 0.2),
    T.ToTensor(), T.Normalize(MEAN, STD),
])
TF_AVAL = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(MEAN, STD)])


# ----------------------------------------------------------------------------
# Dados e partição por paciente
# ----------------------------------------------------------------------------
def collect_files(root):
    rows = []
    for p in Path(root).rglob("*"):
        parts = [x.lower() for x in p.parts]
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
        rows.append((str(p), label, "test" if "test" in parts else "train"))
    return pd.DataFrame(rows, columns=["path", "label", "split"])


def patient_id(path):
    """Extrai o identificador do paciente a partir do nome do arquivo."""
    n = path.split("/")[-1]
    m = re.match(r"(person\d+)_", n, re.I)
    if m:
        return m.group(1).lower()
    m = re.search(r"(IM-\d+)", n, re.I)
    return m.group(1).lower() if m else n


def make_split(df, seed=42):
    """Divide o treino oficial em treino e validação sem misturar pacientes.
    O teste é a partição oficial."""
    d = df.copy()
    d["grp"] = d.path.map(patient_id)
    tr_all = np.where(d.split == "train")[0]
    te = np.where(d.split == "test")[0]
    y = d.label.iloc[tr_all].map(IDX).values
    sgkf = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed)
    a, b = next(sgkf.split(tr_all, y, d.grp.iloc[tr_all]))
    tr, va = tr_all[a], tr_all[b]
    assert not set(d.grp.iloc[tr]) & set(d.grp.iloc[va]), "vazamento entre treino e validação"
    return d, tr, va, te


class ImgDS(Dataset):
    def __init__(self, paths, y, idx, tf):
        self.paths, self.y, self.idx, self.tf = paths, y, idx, tf

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        return self.tf(Image.open(self.paths[j]).convert("RGB")), self.y[j]


# ----------------------------------------------------------------------------
# Modelos: últimos blocos + normalização final descongelados; cabeça linear
# sobre [CLS, média dos tokens de patch]
# ----------------------------------------------------------------------------
class NetRad(nn.Module):
    def __init__(self, n_blocks=4):
        super().__init__()
        from transformers import AutoModel
        self.bb = AutoModel.from_pretrained("microsoft/rad-dino")
        for p in self.bb.parameters():
            p.requires_grad = False
        for blk in self.bb.encoder.layer[-n_blocks:]:
            for p in blk.parameters():
                p.requires_grad = True
        for p in self.bb.layernorm.parameters():
            p.requires_grad = True
        self.head = nn.Linear(1536, 3)

    def forward(self, x):
        h = self.bb(pixel_values=x).last_hidden_state
        return self.head(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1))


class NetDino(nn.Module):
    def __init__(self, n_blocks=4):
        super().__init__()
        self.bb = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
        for p in self.bb.parameters():
            p.requires_grad = False
        for blk in self.bb.blocks[-n_blocks:]:
            for p in blk.parameters():
                p.requires_grad = True
        for p in self.bb.norm.parameters():
            p.requires_grad = True
        self.head = nn.Linear(768, 3)

    def forward(self, x):
        o = self.bb.forward_features(x)
        return self.head(torch.cat([o["x_norm_clstoken"], o["x_norm_patchtokens"].mean(1)], 1))


# Configuração por modelo (as taxas de aprendizado e o escalonamento diferem)
CONFIG = {
    "rad-dino": dict(net=NetRad, prefixo="rad", lr_bb=5e-6, cosseno=True),
    "dinov2": dict(net=NetDino, prefixo="dinov2", lr_bb=1e-5, cosseno=False),
}


@torch.no_grad()
def predict_proba(net, ds):
    net.eval()
    P = []
    for x, _ in DataLoader(ds, batch_size=64, num_workers=2):
        with torch.autocast("cuda", enabled=device == "cuda"):
            logits = net(x.to(device))
        P.append(torch.softmax(logits.float(), 1).cpu().numpy())
    return np.concatenate(P)


def finetune(modelo, seed, paths, Y, TR, VA, TE, n_blocks=4, epochs=8, bs=32, lr_head=1e-3):
    cfg = CONFIG[modelo]
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = cfg["net"](n_blocks).to(device)
    w = torch.tensor(len(TR) / (3 * np.bincount(Y[TR])), dtype=torch.float32, device=device)
    opt = torch.optim.AdamW([
        {"params": [p for p in net.bb.parameters() if p.requires_grad], "lr": cfg["lr_bb"]},
        {"params": net.head.parameters(), "lr": lr_head}], weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs) if cfg["cosseno"] else None
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    ds_va = ImgDS(paths, Y, VA, TF_AVAL)
    best, best_state = -1, None
    for ep in range(epochs):
        net.train()
        loader = DataLoader(ImgDS(paths, Y, TR, TF_TREINO), batch_size=bs, shuffle=True,
                            num_workers=2, drop_last=True)
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            with torch.autocast("cuda", enabled=device == "cuda"):
                loss = F.cross_entropy(net(x), y, weight=w)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        if sched is not None:
            sched.step()
        f1 = f1_score(Y[VA], predict_proba(net, ds_va).argmax(1), average="macro")
        print(f"  semente {seed} época {ep + 1}: F1-macro na validação {f1:.4f}", flush=True)
        if f1 > best:
            best, best_state = f1, copy.deepcopy(net.state_dict())
    net.load_state_dict(best_state)
    Pv = predict_proba(net, ds_va)
    Pt = predict_proba(net, ImgDS(paths, Y, TE, TF_AVAL))   # teste avaliado uma única vez
    np.savez(f"probs_{cfg['prefixo']}_ft_seed{seed}.npz", Pv=Pv, yv=Y[VA], Pt=Pt, yt=Y[TE])
    pred = Pt.argmax(1)
    return (accuracy_score(Y[TE], pred), f1_score(Y[TE], pred, average="macro"), best,
            confusion_matrix(Y[TE], pred, labels=[0, 1, 2]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", choices=list(CONFIG), required=True)
    ap.add_argument("--sementes", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--dados", default=DATA_ROOT)
    args = ap.parse_args()

    df = collect_files(args.dados)
    d, TR, VA, TE = make_split(df)
    Y = d.label.map(IDX).values
    paths = d.path.tolist()
    print(f"treino {len(TR)} | validação {len(VA)} | teste {len(TE)} | dispositivo: {device}")

    res = [finetune(args.modelo, s, paths, Y, TR, VA, TE) for s in args.sementes]
    a = np.array([r[:3] for r in res])
    print(f"{args.modelo} ajuste fino (4 blocos) | acurácia {a[:, 0].mean() * 100:.2f} ± {a[:, 0].std() * 100:.2f}"
          f" | F1-macro {a[:, 1].mean() * 100:.2f} ± {a[:, 1].std() * 100:.2f}"
          f" | F1-macro (validação) {a[:, 2].mean() * 100:.2f}")
    print("Matriz de confusão somada (linhas: real; colunas: previsto; ordem normal, bacteriana, viral):")
    print(sum(r[3] for r in res))


if __name__ == "__main__":
    main()
