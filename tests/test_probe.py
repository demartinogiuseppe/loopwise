import copy
import math

import torch

from conftest import make_model
from loopwise.probe import (ProbeConfig, evaluate_candidate, fit_calibration, group_dispersion,
                           layer_ablations, make_batches, mean_nll, probe, report_markdown, weight_distances)


def _batches(n=96, seq=32, vocab=128):
    ids = torch.randint(0, vocab, (1, n), generator=torch.Generator().manual_seed(3))
    return make_batches(ids, seq, torch.device("cpu"))


def test_group_dispersion_matches_direct():
    m = make_model("llama")
    D, sq = weight_distances(m)
    group = [1, 3, 5]
    layers = m.model.layers
    names = [n for n, p in layers[0].named_parameters() if p.dim() == 2]
    for i, got in zip(group, group_dispersion(D, sq, group)):
        num = den = 0.0
        for n in names:
            ws = [dict(layers[j].named_parameters())[n].detach().double() for j in group]
            mean = sum(ws) / len(ws)
            w = dict(layers[i].named_parameters())[n].detach().double()
            num += float(((w - mean) ** 2).sum())
            den += float((w ** 2).sum())
        assert math.isclose(got, num / den, rel_tol=1e-4)


def test_skip_equals_identity_layer():
    m = make_model("llama")
    b = _batches()
    base = mean_nll(m, b)
    abl = layer_ablations(m, b, base)
    ident = copy.deepcopy(m)
    with torch.no_grad():
        ident.model.layers[2].self_attn.o_proj.weight.zero_()
        ident.model.layers[2].mlp.down_proj.weight.zero_()
    assert math.isclose(abl["skip_dnll"][2], mean_nll(ident, b) - base, abs_tol=1e-5)
    # hooks are removed afterwards
    assert math.isclose(mean_nll(m, b), base, abs_tol=1e-6)


def test_repeat_equals_duplicated_layer():
    m = make_model("llama")
    b = _batches()
    base = mean_nll(m, b)
    abl = layer_ablations(m, b, base)
    dup = copy.deepcopy(m)
    layers = list(dup.model.layers)
    dup.model.layers = torch.nn.ModuleList(layers[:3] + [layers[2]] + layers[3:])
    dup.config.num_hidden_layers += 1
    if getattr(dup.config, "layer_types", None):
        dup.config.layer_types = dup.config.layer_types[:3] + [dup.config.layer_types[2]] + dup.config.layer_types[3:]
    assert math.isclose(abl["repeat_dnll"][2], mean_nll(dup, b) - base, abs_tol=1e-4)


def test_identity_candidate_has_zero_gap():
    m = make_model("qwen2")
    b = _batches()
    r = evaluate_candidate(m, b, 1, 1, 4, 1, ProbeConfig(core_init="subset"))
    assert math.isclose(r["nll"], mean_nll(m, b), abs_tol=1e-5)


def test_fit_calibration():
    pts = [{"untrained_dlogppl": 1.0, "trained_dlogppl": 0.2}, {"untrained_dlogppl": 3.0, "trained_dlogppl": 0.6}]
    a, b = fit_calibration(pts)
    assert math.isclose(b, 0.2) and math.isclose(a, 0.0, abs_tol=1e-12)
    assert fit_calibration(pts[:1]) is None


def test_probe_end_to_end():
    m = make_model("llama")
    ids = torch.randint(0, 128, (1, 128), generator=torch.Generator().manual_seed(0))
    res = probe(m, ids, ProbeConfig(iters=(2,), top_k_per_iter=1, extra_configs=[(1, 1, 2, 2)]),
                seq_len=32, log=lambda *_: None)
    assert res["num_layers"] == 6 and len(res["layers"]["skip_dnll"]) == 6
    assert {(c["prelude"], c["coda"], c["core_layers"], c["iters"]) for c in res["candidates"]} >= {(1, 1, 2, 2)}
    for c in res["candidates"]:
        assert c["params"] < sum(p.numel() for p in m.parameters())
        assert c["verdict"] in ("conviene", "da provare", "non conviene", "promettente (sotto la calibrazione)")
    assert "Verdetto" in report_markdown(res)


def test_verdict_below_calibration_is_not_a_number():
    from loopwise.probe import verdict
    v = verdict({"untrained_dlogppl": 0.5}, (-1.6, 0.47), ProbeConfig(), (4.3, 4.9))
    assert v["label"].startswith("promettente") and v["predicted_trained_ppl_ratio"] is None
    v = verdict({"untrained_dlogppl": 4.5}, (-1.6, 0.47), ProbeConfig(), (4.3, 4.9))
    assert v["label"] in ("conviene", "da provare") and v["predicted_trained_ppl_ratio"] is not None
