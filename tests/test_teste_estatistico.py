import pandas as pd
import pytest
from scipy import stats

from scripts.teste_estatistico import holm, t_pareado


def test_t_pareado_igual_ao_scipy():
    a, b = pd.Series([91.5, 94.2, 93.0, 92.4, 90.5]), pd.Series([56.7, 62.9, 57.5, 51.4, 69.2])
    nosso, ref = t_pareado(a - b), stats.ttest_rel(a, b)
    ic = ref.confidence_interval()
    assert [nosso[c] for c in ("t", "p", "ic_inf", "ic_sup")] == pytest.approx([ref.statistic, ref.pvalue, ic.low, ic.high])


def test_holm_conta_feita_a_mao():
    # ordenados: 0.01×4, 0.02×3, 0.03×2 (= 0.06, empata com o anterior), 0.60×1; a ordem original é mantida
    assert holm(pd.Series([0.03, 0.01, 0.60, 0.02])).tolist() == pytest.approx([0.06, 0.04, 0.60, 0.06])
    # 0.02×3 = 0.06; 0.025×2 = 0.05 sobe para 0.06 (não fica abaixo do anterior); 0.9
    assert holm(pd.Series([0.02, 0.025, 0.9])).tolist() == pytest.approx([0.06, 0.06, 0.9])
    assert holm(pd.Series([0.6, 0.7])).tolist() == [1, 1]
