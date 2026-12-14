"""Teste t pareado por semente, com correção de Holm, sobre a HM do meta-teste.

A unidade independente é a semente (n = 5): os 1.000 episódios repetem os mesmos pacientes, e as 4
magnificações de uma semente têm os mesmos pacientes no meta-teste (D24). Por isso a HM é resumida
em um número por semente antes do teste. Cada pergunta é uma família de 6 comparações, e o Holm é
aplicado dentro dela.

Uso: uv run python -m scripts.teste_estatistico
"""
from pathlib import Path

import pandas as pd
from scipy import stats

from src.episodes import MAGS
from src.splits import SEEDS

MTST = Path("results/mtst")
SAIDA = Path("results/estatistica")
CONFIANCA = 0.95


def t_pareado(dif):
    """Teste t sobre as diferenças (uma por semente): a média delas é diferente de zero?"""
    n = len(dif)
    media, dp = dif.mean(), dif.std(ddof=1)
    erro_padrao = dp / n ** 0.5  # incerteza da média
    t = media / erro_padrao
    p = 2 * stats.t.sf(abs(t), df=n - 1)  # 2 ×: conta diferenças para os dois lados
    margem = stats.t.ppf((1 + CONFIANCA) / 2, df=n - 1) * erro_padrao
    return {"dif": media, "dp": dp, "erro_padrao": erro_padrao, "t": t,
            "ic_inf": media - margem, "ic_sup": media + margem, "p": p}


def holm(ps):
    """Menor p × m, segundo × (m − 1), ..., maior × 1; nenhum fica abaixo do anterior nem acima de 1."""
    ordenados = ps.sort_values()
    fatores = range(len(ps), 0, -1)
    return (ordenados * fatores).cummax().clip(upper=1).reindex(ps.index)


def hm_por_semente(df):
    """Uma linha por semente: média dos episódios em cada rodada e depois das 4 magnificações."""
    rodada = df.groupby(["backbone", "protocolo", "k_shot", "semente", "magnificacao"]).hm.mean()
    assert len(rodada) == 2 * 3 * 3 * len(SEEDS) * len(MAGS), "grade incompleta"
    return rodada.groupby(["backbone", "protocolo", "k_shot", "semente"]).mean().unstack(["backbone", "protocolo", "k_shot"])


def testa(hm, comparacoes):
    """comparacoes: {nome: (coluna a, coluna b)}; testa a − b, com Holm entre todas elas."""
    tabela = pd.DataFrame({nome: t_pareado(hm[a] - hm[b]) for nome, (a, b) in comparacoes.items()}).T
    tabela["p_holm"] = holm(tabela.p)
    return tabela


def main():
    hm = hm_por_semente(pd.concat(pd.read_csv(MTST / f"{mag}_seed{s}.csv") for s in SEEDS for mag in MAGS))
    protocolo = testa(hm, {f"P-IMG − P-PAC | {b} | k={k}": ((b, "P-IMG", k), (b, "P-PAC", k))
                           for b in ("imagenet", "meta") for k in (1, 5, 10)})
    meta_treino = testa(hm, {f"meta − imagenet | {p} | k={k}": (("meta", p, k), ("imagenet", p, k))
                             for p in ("P-IMG", "P-PAC") for k in (1, 5, 10)})

    SAIDA.mkdir(parents=True, exist_ok=True)
    testes = pd.concat([protocolo, meta_treino])
    testes.to_csv(SAIDA / "testes.csv", index_label="comparacao")
    jamovi = hm.copy()  # formato largo do jamovi: uma linha por semente, uma coluna por condição
    jamovi.columns = [f"{b}_{p.replace('-', '')}_k{k}" for b, p, k in hm.columns]
    jamovi.to_csv(SAIDA / "hm_por_semente_jamovi.csv")
    print(testes.to_string(float_format="{:.3g}".format))


if __name__ == "__main__":
    main()
