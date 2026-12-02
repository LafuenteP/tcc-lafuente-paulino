# TCC 1 — Classificação de radiografias torácicas e explicabilidade por gargalo de conceito

Código do Trabalho de Conclusão de Curso de Lafuente Paulino da Silva
(Ciência da Computação, UFC Quixadá), orientado pelo Prof. Nator Junior Carvalho da Costa.

## Conteúdo

| Caminho | Descrição |
|---|---|
| `src/benchmark_extratores.py` | Linha de base: extratores congelados (VGG19, MobileNetV3, ConvNeXt, DINOv2) com regressão logística e MLP na base pediátrica |
| `src/ajuste_fino.py` | Ajuste fino parcial (4 últimos blocos) do RAD-DINO e do DINOv2 na base pediátrica |
| `src/rejeicao.py` | Análise de rejeição por confiança sobre as probabilidades do ajuste fino |
| `src/benchmark_brax.py` | Experimento preliminar na BRAX (pneumonia contra sem achados) |
| `results/` | Probabilidades de validação e de teste do RAD-DINO com ajuste parcial (3 sementes) |

## Dados

Os dados não são redistribuídos.

- **Base pediátrica:** Kermany et al. (2018), obtida do Kaggle (`paultimothymooney/chest-xray-pneumonia`). Os scripts a esperam em `/content/chest_xray`.
- **BRAX:** Reis et al. (2022), obtida do PhysioNet. O diretório é definido pela variável de ambiente `BRAX_ROOT` (padrão `C:\BRAX`).

## Reprodução

```bash
pip install torch torchvision transformers scikit-learn pandas pillow kagglehub

python src/benchmark_extratores.py                       # Tabela 8
python src/ajuste_fino.py --modelo rad-dino              # Tabela 9, RAD-DINO com ajuste parcial
python src/ajuste_fino.py --modelo dinov2                # Tabela 9, DINOv2 com ajuste fino
cd results && python ../src/rejeicao.py --prefixo rad    # Tabela 11
python src/benchmark_brax.py                             # Tabela 12
```

Sementes usadas: 42, 43 e 44. A GPU não é determinística: reexecuções da mesma semente
podem variar em até cerca de 1,5 ponto percentual de acurácia. Os arquivos em `results/`
são os de uma reexecução e podem diferir ligeiramente dos valores das tabelas do texto.

## Referências

- Kermany et al. (2018). *Identifying medical diagnoses and treatable diseases by image-based deep learning.* Cell.
- Reis et al. (2022). *BRAX, Brazilian labeled chest x-ray dataset.* Scientific Data.
- Pérez-García et al. (2025). *Exploring scalable medical image encoders beyond text supervision.* Nature Machine Intelligence.
