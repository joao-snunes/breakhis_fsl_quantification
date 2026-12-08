"""Rodada das curvas: pula o que já tem "fim" e treina o resto com épocas fixas, sem early stopping."""

import json

from scripts import run_curvas


def test_pula_completos_e_desliga_early_stopping(tmp_path, monkeypatch):
    monkeypatch.setattr(run_curvas, "RESULTS", tmp_path)
    chamadas = []
    monkeypatch.setattr(run_curvas, "treina", lambda seed, mag, div, **kw: chamadas.append((seed, mag, div, kw)))
    pronto = tmp_path / "40_pac_seed0" / "config.json"
    pronto.parent.mkdir()
    pronto.write_text(json.dumps({"inicio": "x", "fim": "y"}))

    run_curvas.roda_curvas(seeds=[0], mags=[40])
    kw = {"max_epocas": run_curvas.EPOCAS, "paciencia": None, "pasta_base": tmp_path}
    assert chamadas == [(0, 40, "img", kw)]
