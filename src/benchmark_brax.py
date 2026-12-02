"""
Experimento preliminar na BRAX: pneumonia contra sem achados, com extratores
pré-treinados congelados.

Fluxo: PNG -> extrator congelado -> vetor de características ->
regressão logística ou MLP. Mesma grade da base pediátrica (4 extratores e
2 cabeças), com as seguintes diferenças:
  - tarefa binária (Pneumonia == 1 contra No Finding == 1);
  - todas as incidências (ViewPosition), com negativos pareados por incidência;
  - validação cruzada em 5 dobras agrupada por paciente;
  - métricas: acurácia, F1-macro e AUC (média e desvio padrão entre as dobras).

Uso:
    python benchmark_brax.py
O diretório da BRAX pode ser definido pela variável de ambiente BRAX_ROOT
(padrão: C:\\BRAX).
"""
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision.models as tvm
import torchvision.transforms as T
from PIL import Image
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

# ----------------------------------------------------------------------------
# Configuração
# ----------------------------------------------------------------------------
BRAX_ROOT = Path(os.environ.get("BRAX_ROOT", r"C:\BRAX"))   # contém images/ e a planilha
CSV_PATH = BRAX_ROOT / "master_spreadsheet_update.csv"
OUT_DIR = Path("resultados_brax")
EXTRATORES = ["vgg19", "mobilenet_v3_large", "convnext_tiny", "dinov2_vits14"]
# Para um teste rápido, use apenas dois extratores:
# EXTRATORES = ["mobilenet_v3_large", "dinov2_vits14"]

# Se existir a pasta gerada por preparar_brax.py (imagens já redimensionadas para
# 224x224), ela é usada no lugar dos PNGs originais.
_prep = Path(os.environ.get("COORTE_DIR", "brax_224"))
COORTE_PREPARADA_DIR = _prep if (_prep / "coorte_pneumonia.csv").exists() else None

SEED = 42
N_FOLDS = 5
MATCH_VIEW = True      # negativos com a mesma distribuição de ViewPosition dos positivos
BATCH_SIZE = 32
NUM_WORKERS = 4        # usar 0 caso ocorra erro no Windows

device = "cuda" if torch.cuda.is_available() else "cpu"
warnings.filterwarnings("ignore", category=ConvergenceWarning)


# ----------------------------------------------------------------------------
# 1. Coorte: pneumonia (1.0) contra sem achados (No Finding == 1.0)
# ----------------------------------------------------------------------------
def _legivel(path):
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


def build_cohort():
    df = pd.read_csv(CSV_PATH)
    df["path"] = df["PngPath"].apply(lambda p: str(BRAX_ROOT / p))
    df["existe"] = df["path"].apply(os.path.exists)
    print(f"{len(df)} linhas na planilha; {int(df['existe'].sum())} PNGs encontrados em {BRAX_ROOT}")
    df = df[df["existe"]].copy()
    df["incidencia"] = df["ViewPosition"].fillna("NA")

    pos = df[df["Pneumonia"] == 1.0]
    neg_pool = df[(df["No Finding"] == 1.0) & (df["Pneumonia"] != 1.0)]

    if MATCH_VIEW:
        partes = []
        for v, n in pos["incidencia"].value_counts().items():
            cand = neg_pool[neg_pool["incidencia"] == v]
            partes.append(cand.sample(min(n, len(cand)), random_state=SEED))
        neg = pd.concat(partes)
        falta = len(pos) - len(neg)
        if falta > 0:  # incidência sem negativos suficientes: completa por amostragem aleatória
            neg = pd.concat([neg, neg_pool.drop(neg.index).sample(falta, random_state=SEED)])
    else:
        neg = neg_pool.sample(len(pos), random_state=SEED)

    cols = ["path", "PatientID", "incidencia", "Manufacturer"]
    coorte = pd.concat([pos[cols].assign(y=1), neg[cols].assign(y=0)]).reset_index(drop=True)

    # Remove PNGs corrompidos por downloads interrompidos.
    ok = coorte["path"].apply(_legivel)
    if (~ok).any():
        print(f"Aviso: {int((~ok).sum())} PNGs ilegíveis removidos (baixar novamente).")
    coorte = coorte[ok].reset_index(drop=True)

    print("\n=== COORTE ===")
    print(f"{len(coorte)} imagens, {coorte['PatientID'].nunique()} pacientes")
    print(coorte["y"].value_counts().rename({1: "pneumonia", 0: "sem achados"}))
    print("\nIncidência por classe:")
    print(pd.crosstab(coorte["incidencia"], coorte["y"]))
    return coorte


def carregar_coorte_preparada():
    coorte = pd.read_csv(COORTE_PREPARADA_DIR / "coorte_pneumonia.csv")
    coorte["path"] = coorte["arquivo"].apply(lambda a: str(COORTE_PREPARADA_DIR / a))
    print(f"Usando coorte preparada em {COORTE_PREPARADA_DIR}")
    print(f"{len(coorte)} imagens, {coorte['PatientID'].nunique()} pacientes")
    print(coorte["y"].value_counts().rename({1: "pneumonia", 0: "sem achados"}))
    return coorte


# ----------------------------------------------------------------------------
# 2. Extratores congelados (os mesmos da base pediátrica)
# ----------------------------------------------------------------------------
def build_extractor(name):
    if name == "vgg19":
        m = tvm.vgg19(weights=tvm.VGG19_Weights.IMAGENET1K_V1)
        m.classifier = m.classifier[:-1]            # vetor de 4096
    elif name == "mobilenet_v3_large":
        m = tvm.mobilenet_v3_large(weights=tvm.MobileNet_V3_Large_Weights.IMAGENET1K_V1)
        m.classifier = torch.nn.Identity()          # vetor de 960
    elif name == "convnext_tiny":
        m = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        m.classifier[-1] = torch.nn.Identity()      # vetor de 768
    elif name == "dinov2_vits14":
        m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")   # vetor de 384
    else:
        raise ValueError(f"extrator desconhecido: {name}")
    m.eval().to(device)
    for p in m.parameters():
        p.requires_grad = False
    return m


TF = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class ImgDS(Dataset):
    """Definido no nível do módulo para funcionar com num_workers > 0 no Windows."""
    def __init__(self, paths):
        self.paths = list(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return TF(Image.open(self.paths[i]).convert("RGB"))   # 1 canal -> 3 canais


def extract(paths, name):
    model = build_extractor(name)
    feats = []
    with torch.no_grad():
        for x in DataLoader(ImgDS(paths), batch_size=BATCH_SIZE, num_workers=NUM_WORKERS):
            feats.append(model(x.to(device)).float().cpu().numpy())
    return np.concatenate(feats)


# ----------------------------------------------------------------------------
# 3. Avaliação: validação cruzada estratificada, agrupada por paciente
# ----------------------------------------------------------------------------
def avaliar(X, coorte, name):
    y = coorte["y"].values
    grupos = coorte["PatientID"].values
    skf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    metricas = {"logreg": [], "mlp": []}
    cms = {"logreg": np.zeros((2, 2), int), "mlp": np.zeros((2, 2), int)}

    for tr, te in skf.split(X, y, grupos):
        sc = StandardScaler().fit(X[tr])
        Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        cabecas = {
            "logreg": LogisticRegression(max_iter=2000, class_weight="balanced"),
            "mlp": MLPClassifier(hidden_layer_sizes=(256,), early_stopping=True,
                                 max_iter=300, random_state=SEED),
        }
        for cname, clf in cabecas.items():
            clf.fit(Xtr, y[tr])
            pred = clf.predict(Xte)
            prob = clf.predict_proba(Xte)[:, 1]
            metricas[cname].append((
                accuracy_score(y[te], pred),
                f1_score(y[te], pred, average="macro"),
                roc_auc_score(y[te], prob),
            ))
            cms[cname] += confusion_matrix(y[te], pred, labels=[0, 1])

    out = []
    for cname, vals in metricas.items():
        v = np.array(vals)
        m, s = v.mean(axis=0), v.std(axis=0)
        out.append(dict(
            extrator=name, cabeca=cname, dim=X.shape[1],
            acuracia=round(m[0], 4), acuracia_dp=round(s[0], 4),
            f1_macro=round(m[1], 4), f1_macro_dp=round(s[1], 4),
            auc=round(m[2], 4), auc_dp=round(s[2], 4),
        ))
        print(f"\n[{name} + {cname}] Matriz de confusão somada nos {N_FOLDS} folds "
              f"(linhas: real; colunas: previsto; ordem [sem achados, pneumonia]):")
        print(cms[cname])
    return out


# ----------------------------------------------------------------------------
# 4. Execução
# ----------------------------------------------------------------------------
def main():
    OUT_DIR.mkdir(exist_ok=True)
    print(f"Dispositivo: {device}")

    coorte = carregar_coorte_preparada() if COORTE_PREPARADA_DIR else build_cohort()
    coorte.to_csv(OUT_DIR / "coorte_pneumonia.csv", index=False)

    resultados = []
    for nome in EXTRATORES:
        print(f"\n=== {nome} ===")
        try:
            arq = OUT_DIR / f"brax_feats_{nome}.npy"
            X = np.load(arq) if arq.exists() else None
            if X is not None and len(X) != len(coorte):
                print("Cache com tamanho diferente da coorte atual: extraindo novamente.")
                X = None
            if X is None:
                X = extract(coorte["path"].values, nome)
                np.save(arq, X)
            else:
                print(f"Características carregadas de {arq}")
            resultados += avaliar(X, coorte, nome)
        except Exception as e:
            print(f"FALHOU {nome}: {e}")

    tab = pd.DataFrame(resultados)
    print("\n=== Resultados (média entre dobras) ===")
    print(tab.to_string(index=False))
    tab.to_csv(OUT_DIR / "resultados_benchmark_brax.csv", index=False)
    print(f"\nResultados salvos em {OUT_DIR / 'resultados_benchmark_brax.csv'}")


if __name__ == "__main__":
    main()
