"""Rodada de diagnóstico: os 40 treinos com épocas fixas, sem early stopping.

Serve para a curva de overfitting (AUC da cabeça no mtrn × na mval, por época) e para ver,
depois, qual época cada paciência escolheria. Não substitui a grade: os resultados do
meta-teste continuam os de results/train. Grava em results/train_curvas/, sem avaliação no
mtst. Pula o que já tem "fim" no config.json, como a grade.

Uso (Windows): UV_NO_SYNC=1 uv run python -u -m scripts.run_curvas
"""

from pathlib import Path

from scripts.run_grid import completo
from src.episodes import MAGS
from src.splits import SEEDS
from src.train import DIVISOES, treina

EPOCAS = 80  # cobre a época mais tardia escolhida na grade (63) e o treino mais longo (73)
RESULTS = Path("results/train_curvas")


def roda_curvas(seeds=SEEDS, mags=MAGS):
    for seed in seeds:
        for mag in mags:
            for div in DIVISOES:
                if not completo(RESULTS / f"{mag}_{div}_seed{seed}" / "config.json"):
                    print(f"===== curva {div} | semente {seed} | {mag}x", flush=True)
                    treina(seed, mag, div, max_epocas=EPOCAS, paciencia=None, pasta_base=RESULTS)


if __name__ == "__main__":
    roda_curvas()
