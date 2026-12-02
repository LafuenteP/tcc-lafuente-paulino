"""
Análise de rejeição por confiança sobre as probabilidades do ajuste fino
(arquivos probs_<modelo>_ft_seed<semente>.npz gerados por ajuste_fino.py).

A confiança é a maior probabilidade do softmax. Uma imagem é aceita quando a
confiança alcança o limiar. Reporta cobertura, acurácia e F1-macro sobre as
imagens aceitas para:
  - limiares fixos (0,6; 0,7 e 0,8);
  - limiar escolhido na validação por quantil da confiança (rejeitar 10% e 20%);
  - limiar escolhido na validação para atingir 95% de acurácia, com cobertura
    mínima de 50% (regra descrita, mas não adotada, no texto).

Uso:
    python rejeicao.py --prefixo rad
"""
import argparse

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

SEMENTES = [42, 43, 44]


def selecao(P, y, limiar):
    """Devolve cobertura, acurácia e F1-macro sobre as imagens aceitas."""
    conf, pred = P.max(1), P.argmax(1)
    keep = conf >= limiar
    if not keep.any():
        return 0.0, np.nan, np.nan
    return (keep.mean(), (pred[keep] == y[keep]).mean(),
            f1_score(y[keep], pred[keep], average="macro"))


def limiar_na_val(Pv, yv, alvo=0.95, cob_min=0.5):
    """Menor limiar que atinge a acurácia-alvo na validação com a cobertura mínima."""
    for t in np.linspace(1 / 3, 0.999, 300):
        cob, acc, _ = selecao(Pv, yv, t)
        if cob >= cob_min and acc >= alvo:
            return t
    return None


def media_dp(r, i, escala=100):
    return f"{r[:, i].mean() * escala:.2f} ± {r[:, i].std() * escala:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefixo", default="rad", help="prefixo dos arquivos .npz (rad ou dinov2)")
    args = ap.parse_args()
    dados = {s: np.load(f"probs_{args.prefixo}_ft_seed{s}.npz") for s in SEMENTES}

    print("== Diagnóstico por semente ==")
    for s, z in dados.items():
        conf = z["Pt"].max(1)
        ok = z["Pt"].argmax(1) == z["yt"]
        print(f"semente {s}: acurácia {ok.mean() * 100:.2f}% | confiança média nos acertos "
              f"{conf[ok].mean():.3f} e nos erros {conf[~ok].mean():.3f}")

    print("\n== Limiares fixos ==")
    for tt in (0.6, 0.7, 0.8):
        r = np.array([selecao(z["Pt"], z["yt"], tt) for z in dados.values()])
        print(f"limiar {tt}: cobertura {media_dp(r, 0)} | acurácia {media_dp(r, 1)} | F1-macro {media_dp(r, 2)}")

    print("\n== Limiar da validação por quantil da confiança ==")
    for frac in (0.10, 0.15, 0.20):
        r = []
        for z in dados.values():
            t = np.quantile(z["Pv"].max(1), frac)
            r.append(selecao(z["Pt"], z["yt"], t))
        r = np.array(r)
        print(f"rejeitando {frac * 100:.0f}%: cobertura {media_dp(r, 0)} | acurácia {media_dp(r, 1)}")

    print("\n== Limiar da validação para 95% de acurácia (cobertura mínima de 50%) ==")
    for s, z in dados.items():
        t = limiar_na_val(z["Pv"], z["yv"])
        if t is None:
            print(f"semente {s}: nenhum limiar atinge o critério")
            continue
        cv = selecao(z["Pv"], z["yv"], t)
        cob, acc, f1 = selecao(z["Pt"], z["yt"], t)
        print(f"semente {s}: limiar {t:.3f} | validação: cobertura {cv[0] * 100:.1f}%, acurácia {cv[1] * 100:.2f}% | "
              f"teste: cobertura {cob * 100:.1f}%, acurácia {acc * 100:.2f}%")

    print("\n== Erros entre as imagens aceitas com limiar 0,7 ==")
    for s, z in dados.items():
        keep = z["Pt"].max(1) >= 0.7
        cm = confusion_matrix(z["yt"][keep], z["Pt"].argmax(1)[keep], labels=[0, 1, 2])
        print(f"semente {s}: normal->viral {cm[0, 2]} | normal->bacteriana {cm[0, 1]} | "
              f"bacteriana->viral {cm[1, 2]} | viral->bacteriana {cm[2, 1]}")


if __name__ == "__main__":
    main()
