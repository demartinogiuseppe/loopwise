"""Loop-worthiness probe: estimate *before training* whether looping a model is worthwhile.

Everything here runs with frozen weights and no training, in minutes on a small GPU:

1. **Layer statistics** (one forward pass per batch, hooks on every decoder layer):
   angular distance between the input and output of each layer, relative update norm,
   and the cosine similarity between the *updates* of different layers (functional
   similarity: layers that push the residual stream in the same direction are good
   candidates for weight sharing).
2. **Ablations**: increase of NLL when each layer is *skipped* (importance) or *repeated*
   twice with the same weights (tolerance to repetition, the basic operation of a loop).
3. **Weight dispersion**: how far each layer is from the average of the layers that the
   ``average`` init would tie together (data-free, exact for the pairs that matter).
4. **Candidates**: every partition (prelude P, coda C, core K × T iterations, iso-depth
   ``K*T == M``) is ranked by a cheap proxy (sum over the span of
   ``skip_dnll * dispersion``), then the best ones are really loopified (no training) and
   their perplexity, parameter count and speed are measured.
5. **Verdict**: the untrained perplexity gap of the best candidate and the fraction of parameters
   it removes are mapped to a predicted post-training gap with a linear fit (in ln ppl) on
   calibration points (real training runs), with a leave-one-out error as indicative range.
   It is an estimate: it is reliable to rule out bad candidates, not to guarantee good ones.
"""

from __future__ import annotations

import copy
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

import torch
from torch import nn

from .config import LoopConfig, LoopLoraConfig
from .core import _get_hidden, _out_hidden, _replace_out, _with_hidden
from .model import to_looped
from .registry import get_by_path, resolve_architecture

DEFAULT_CALIBRATION = os.path.join(os.path.dirname(__file__), "probe_calibration.json")


@dataclass
class ProbeConfig:
    iters: tuple[int, ...] = (2, 3, 4)
    min_prelude: int = 1
    min_coda: int = 1
    min_saving: float = 0.10   # minimum fraction of decoder-layer params removed
    top_k_per_iter: int = 2    # candidates really loopified for each T
    core_init: str = "average"
    lora_r: int = 0            # >0: SVD-initialised per-iteration LoRA (needs fp32 copy)
    extra_configs: list[tuple[int, int, int, int]] = field(default_factory=list)  # (P, C, K, T)
    # verdict thresholds on the *predicted trained* ppl ratio
    good_ratio: float = 1.3
    maybe_ratio: float = 2.0
    calibration: str | None = DEFAULT_CALIBRATION


# ---------------------------------------------------------------------------- helpers
def _layers(model: nn.Module) -> nn.ModuleList:
    return get_by_path(model, resolve_architecture(model).layers_path)


@torch.no_grad()
def mean_nll(model: nn.Module, batches: list[torch.Tensor], **kw: Any) -> float:
    tot, n = 0.0, 0
    for x in batches:
        logits = model(x, use_cache=False, **kw).logits.float()
        tot += float(nn.functional.cross_entropy(logits[0, :-1], x[0, 1:], reduction="sum"))
        n += x.shape[1] - 1
    return tot / max(n, 1)


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def make_batches(ids: torch.Tensor, seq_len: int, device: torch.device) -> list[torch.Tensor]:
    ids = ids.reshape(1, -1)
    out = [ids[:, s:s + seq_len] for s in range(0, ids.shape[1], seq_len)]
    return [x.to(device) for x in out if x.shape[1] >= 2]


# ---------------------------------------------------------------------------- 1. layer stats
@torch.no_grad()
def layer_statistics(model: nn.Module, batches: list[torch.Tensor]) -> dict[str, Any]:
    layers = _layers(model)
    N = len(layers)
    store: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def hook(i: int):
        def fn(mod, args, kwargs, out):
            h_in, _ = _get_hidden(args, kwargs)
            store[i] = (h_in[0, 1:].float(), _out_hidden(out)[0, 1:].float())  # drop BOS / sink token
        return fn

    handles = [l.register_forward_hook(hook(i), with_kwargs=True) for i, l in enumerate(layers)]
    ang = torch.zeros(N)
    rel = torch.zeros(N)
    upd_cos = torch.zeros(N, N)
    ntok = 0
    try:
        for x in batches:
            store.clear()
            model(x, use_cache=False)
            deltas = []
            for i in range(N):
                h_in, h_out = store[i]
                c = nn.functional.cosine_similarity(h_in, h_out, dim=-1).clamp(-1, 1)
                ang[i] += float((torch.arccos(c) / math.pi).sum())
                rel[i] += float(((h_out - h_in).norm(dim=-1) / h_in.norm(dim=-1).clamp_min(1e-6)).sum())
                deltas.append(nn.functional.normalize(h_out - h_in, dim=-1))
            D = torch.stack(deltas, 0)                       # N x L x d
            upd_cos += torch.einsum("ild,jld->ij", D, D).cpu()
            ntok += D.shape[1]
    finally:
        for h in handles:
            h.remove()
    return {"angular_distance": (ang / ntok).tolist(), "relative_update": (rel / ntok).tolist(),
            "update_cosine": (upd_cos / ntok).tolist()}


# ---------------------------------------------------------------------------- 2. ablations
@torch.no_grad()
def layer_ablations(model: nn.Module, batches: list[torch.Tensor], base_nll: float) -> dict[str, list[float]]:
    layers = _layers(model)

    def run(i: int, mode: str) -> float:
        busy = [False]

        def fn(mod, args, kwargs, out):
            if busy[0]:
                return None
            h_in, pos = _get_hidden(args, kwargs)
            if mode == "skip":
                return _replace_out(out, h_in)
            busy[0] = True
            try:
                a, kw = _with_hidden(args, kwargs, pos, _out_hidden(out))
                return mod(*a, **kw)
            finally:
                busy[0] = False

        h = layers[i].register_forward_hook(fn, with_kwargs=True)
        try:
            return mean_nll(model, batches) - base_nll
        finally:
            h.remove()

    return {"skip_dnll": [run(i, "skip") for i in range(len(layers))],
            "repeat_dnll": [run(i, "repeat") for i in range(len(layers))]}


# ---------------------------------------------------------------------------- 3. weights
@torch.no_grad()
def weight_distances(model: nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
    """Pairwise squared distance ||W_i - W_j||^2 and squared norms ||W_i||^2 (2-D weights only)."""
    layers = _layers(model)
    N = len(layers)
    D = torch.zeros(N, N, dtype=torch.float64)
    sq = torch.zeros(N, dtype=torch.float64)
    names = [n for n, p in layers[0].named_parameters() if p.dim() == 2]
    params = [dict(l.named_parameters()) for l in layers]
    for n in names:
        # on CPU: N stacked fp32 copies of one weight do not fit next to a multi-GB model on the GPU
        W = torch.stack([params[i][n].detach().cpu().float().flatten() for i in range(N)])
        g = (W @ W.T).double().cpu()
        d = g.diagonal()
        sq += d
        D += d[:, None] + d[None, :] - 2 * g
    return D.clamp_min(0), sq


def group_dispersion(D: torch.Tensor, sq: torch.Tensor, group: list[int]) -> list[float]:
    """Relative distance of each layer to its group mean: ||W_i - mean||^2 / ||W_i||^2."""
    g = len(group)
    if g == 1:
        return [0.0]
    out = []
    sub = D[group][:, group]
    for a, i in enumerate(group):
        # ||W_i - mean||^2 = (1/g) sum_j D_ij - (1/(2 g^2)) sum_jk D_jk
        v = float(sub[a].sum()) / g - float(sub.sum()) / (2 * g * g)
        out.append(max(v, 0.0) / max(float(sq[i]), 1e-12))
    return out


# ---------------------------------------------------------------------------- 4. candidates
def enumerate_candidates(N: int, cfg: ProbeConfig) -> Iterable[tuple[int, int, int, int]]:
    for T in cfg.iters:
        for P in range(cfg.min_prelude, N):
            for C in range(cfg.min_coda, N - P):
                M = N - P - C
                if M < 2 or M % T:
                    continue
                K = M // T
                if K < 1 or (M - K) / N < cfg.min_saving:
                    continue
                yield P, C, K, T


def candidate_proxy(P: int, K: int, T: int, D: torch.Tensor, sq: torch.Tensor,
                    skip_dnll: list[float], upd_cos: torch.Tensor | None, core_init: str) -> dict[str, float]:
    M = K * T
    middle = list(range(P, P + M))
    disp = [0.0] * M
    fsim = []
    for j in range(K):
        group = [middle[i] for i in range(j, M, K)]       # same grouping as core_init="average"
        if core_init == "average":
            for li, v in zip(group, group_dispersion(D, sq, group)):
                disp[li - P] = v
        else:                                             # subset/stepwise: layer replaced by group[0]
            for li in group:
                disp[li - P] = float(D[li, group[0]]) / max(float(sq[li]), 1e-12)
        if upd_cos is not None and len(group) > 1:
            sims = [float(upd_cos[a, b]) for x, a in enumerate(group) for b in group[x + 1:]]
            fsim.append(sum(sims) / len(sims))
    proxy = sum(max(skip_dnll[P + i], 0.0) * min(disp[i], 1.0) for i in range(M))
    return {"proxy_dnll": proxy, "mean_dispersion": sum(disp) / M,
            "functional_similarity": sum(fsim) / len(fsim) if fsim else float("nan")}


def _layer_params(model: nn.Module) -> int:
    return sum(p.numel() for p in _layers(model)[0].parameters())


@torch.no_grad()
def evaluate_candidate(model: nn.Module, batches: list[torch.Tensor], P: int, C: int, K: int, T: int,
                       cfg: ProbeConfig) -> dict[str, Any]:
    dev = batches[0].device
    dtype = next(model.parameters()).dtype
    # A second full copy may not fit on the GPU (e.g. a 3B model on 8 GB): copy on the CPU and move
    # only the (smaller) loopified model to the GPU, then bring the original back afterwards.
    size = sum(p.numel() * p.element_size() for p in model.parameters())
    offload = dev.type == "cuda" and torch.cuda.mem_get_info(dev)[0] < 1.3 * size
    if offload:
        model.to("cpu")
        torch.cuda.empty_cache()
    base = copy.deepcopy(model)
    lora = None
    if cfg.lora_r > 0:
        base = base.float()                                # SVD init in fp32
        lora = LoopLoraConfig(r=cfg.lora_r, alpha=2 * cfg.lora_r, init="svd")
    lm = to_looped(base, LoopConfig(prelude=P, coda=C, core_layers=K, core_init=cfg.core_init,
                                  max_iters=T, lora=lora)).to(dev, dtype).eval()
    _sync(dev)
    t0 = time.perf_counter()
    nll = mean_nll(lm, batches)
    _sync(dev)
    sec = time.perf_counter() - t0
    params = sum(p.numel() for p in lm.parameters())
    del lm, base
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    if offload:
        model.to(dev)
    return {"nll": nll, "seconds": sec, "params": params}


# ---------------------------------------------------------------------------- 5. verdict
def load_calibration(path: str | None) -> list[dict[str, Any]]:
    if not path or not os.path.exists(path):
        return []
    with open(path) as f:
        return json.load(f).get("points", [])


def _lstsq(rows: list[list[float]], ys: list[float]) -> list[float] | None:
    """Ordinary least squares via the normal equations (tiny systems, no numpy needed)."""
    n = len(rows[0])
    A = [[sum(r[i] * r[j] for r in rows) for j in range(n)] + [sum(r[i] * y for r, y in zip(rows, ys))]
         for i in range(n)]
    for i in range(n):                                    # Gauss-Jordan with partial pivoting
        piv = max(range(i, n), key=lambda k: abs(A[k][i]))
        if abs(A[piv][i]) < 1e-9:
            return None
        A[i], A[piv] = A[piv], A[i]
        for k in range(n):
            if k != i:
                f = A[k][i] / A[i][i]
                A[k] = [u - f * v for u, v in zip(A[k], A[i])]
    return [A[i][n] / A[i][i] for i in range(n)]


MIN_POINTS_WITH_SAVING = 5  # below this the two-variable fit is not attempted


def fit_calibration(points: list[dict[str, Any]]) -> tuple[float, ...] | None:
    """Least-squares fit of the post-training gap (``trained_dlogppl``) on the calibration points.

    With enough points that record ``param_saving`` (fraction of the model's parameters removed by
    the loop), the fit is ``a + b * untrained_dlogppl + c * param_saving`` and returns ``(a, b, c)``.
    The second term is what the untrained gap alone misses: the capacity removed is never fully
    recovered by uptraining, even when the untrained loop already works well (Qwen2.5-3B P14C12:
    small untrained gap, 20% of the parameters removed, ×1.19 after training). Otherwise it falls
    back to ``a + b * untrained_dlogppl`` and returns ``(a, b)``. Slopes are kept non-negative.
    """
    xs = [p["untrained_dlogppl"] for p in points]
    ys = [p["trained_dlogppl"] for p in points]
    if len(xs) < 2 or max(xs) - min(xs) < 1e-6:
        return None
    if len(points) >= MIN_POINTS_WITH_SAVING and all("param_saving" in p for p in points):
        sol = _lstsq([[1.0, p["untrained_dlogppl"], p["param_saving"]] for p in points], ys)
        if sol is not None and sol[1] >= 0 and sol[2] >= 0:
            return tuple(sol)
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    b = min(max(b, 0.0), 1.0)
    return my - b * mx, b


def predict_dlogppl(fit: tuple[float, ...], untrained_dlogppl: float, param_saving: float | None) -> float:
    """Predicted post-training ``ln(ppl_loop / ppl_orig)`` (never negative)."""
    y = fit[0] + fit[1] * untrained_dlogppl
    if len(fit) > 2:
        if param_saving is None:
            raise ValueError("this calibration fit needs the candidate's param_saving")
        y += fit[2] * param_saving
    return max(y, 0.0)


def calibration_error(points: list[dict[str, Any]]) -> float | None:
    """Leave-one-out RMS error of the fit, in ln-ppl units (each point predicted by a fit on the others).

    It is the honest uncertainty of a prediction: ``exp(±error)`` around the predicted ratio."""
    errs = []
    for i, p in enumerate(points):
        fit = fit_calibration(points[:i] + points[i + 1:])
        if fit is None or (len(fit) > 2 and "param_saving" not in p):
            continue
        errs.append(predict_dlogppl(fit, p["untrained_dlogppl"], p.get("param_saving")) - p["trained_dlogppl"])
    return math.sqrt(sum(e * e for e in errs) / len(errs)) if len(errs) >= 3 else None


EXTRAPOLATION_MARGIN = 0.5  # in untrained dlogppl units


def verdict(best: dict[str, Any], fit: tuple[float, ...] | None, cfg: ProbeConfig,
            x_range: tuple[float, float] | None = None, error: float | None = None) -> dict[str, Any]:
    """``x_range``: span of the calibration points. Far outside it the fit is an extrapolation:
    below it the candidate is *promising* but no number is promised; above it the number is still given
    (a bad sign) but flagged ``extrapolated``: Qwen2.5-0.5B P1C17, untrained gap 7.5 vs calibration max 4.9,
    was predicted ×1.73 and measured ×1.24.
    ``error``: leave-one-out error of the fit (ln units), turned into an indicative range."""
    x = best["untrained_dlogppl"]
    none = {"predicted_trained_ppl_ratio": None, "predicted_range": None, "fit": fit, "extrapolated": False}
    if fit is None:
        return {**none, "label": "undetermined (no calibration)"}
    if x_range is not None and x < x_range[0] - EXTRAPOLATION_MARGIN:
        return {**none, "label": "promising (below calibration)"}
    y = predict_dlogppl(fit, x, best.get("param_saving"))
    pred = math.exp(y)
    rng = (math.exp(max(y - error, 0.0)), math.exp(y + error)) if error else None
    label = ("worth it" if pred <= cfg.good_ratio else
             "worth trying" if pred <= cfg.maybe_ratio else "not worth it")
    extrapolated = x_range is not None and x > x_range[1] + EXTRAPOLATION_MARGIN
    return {"label": label, "predicted_trained_ppl_ratio": pred, "predicted_range": rng, "fit": fit,
            "extrapolated": extrapolated}


# ---------------------------------------------------------------------------- driver
def probe(model: nn.Module, ids: torch.Tensor, cfg: ProbeConfig | None = None, seq_len: int = 512,
          log=print) -> dict[str, Any]:
    """Run the whole probe on ``model`` (an un-loopified HF causal LM) with calibration ``ids``."""
    cfg = cfg or ProbeConfig()
    model.eval()
    dev = next(model.parameters()).device
    batches = make_batches(ids, seq_len, dev)
    N = len(_layers(model))
    n_params = sum(p.numel() for p in model.parameters())
    lp = _layer_params(model)

    t0 = time.perf_counter()
    mean_nll(model, batches[:1])                           # warm-up, so the timing below is fair
    _sync(dev)
    ts = time.perf_counter()
    base_nll = mean_nll(model, batches)
    _sync(dev)
    base_sec = time.perf_counter() - ts
    log(f"[probe] {N} layers, base ppl {math.exp(base_nll):.2f}")
    stats = layer_statistics(model, batches)
    log("[probe] layer statistics done")
    abl = layer_ablations(model, batches, base_nll)
    log("[probe] skip/repeat ablations done")
    D, sq = weight_distances(model)
    upd = torch.tensor(stats["update_cosine"])

    def make(P: int, C: int, K: int, T: int) -> dict[str, Any]:
        M = N - P - C
        return {"prelude": P, "coda": C, "core_layers": K, "iters": T,
                **candidate_proxy(P, K, M // K, D, sq, abl["skip_dnll"], upd, cfg.core_init),
                "param_saving": (M - K) * lp / n_params,
                # analytic cost vs the original model (layers executed, KV-cache size)
                "compute_ratio": (N - M + K * T) / N,
                "kv_ratio_per_iteration": (N - M + K * T) / N,
                "kv_ratio_shared": (N - M + K) / N}

    ranked: dict[int, list[dict[str, Any]]] = {}
    for P, C, K, T in enumerate_candidates(N, cfg):
        ranked.setdefault(T, []).append(make(P, C, K, T))
    chosen = []
    for T, cs in ranked.items():
        cs.sort(key=lambda c: c["proxy_dnll"])
        chosen += cs[: cfg.top_k_per_iter]
    for P, C, K, T in cfg.extra_configs:
        hit = [c for cs in ranked.values() for c in cs
               if (c["prelude"], c["coda"], c["core_layers"], c["iters"]) == (P, C, K, T)]
        if (N - P - C) != K * T:
            raise ValueError(f"extra config P{P} C{C} K{K}x{T}: K*T must equal N-P-C={N - P - C}")
        c = hit[0] if hit else make(P, C, K, T)
        if c not in chosen:
            chosen.append(c)
    log(f"[probe] {sum(len(v) for v in ranked.values())} candidates, converting {len(chosen)}")
    for c in chosen:
        r = evaluate_candidate(model, batches, c["prelude"], c["coda"], c["core_layers"], c["iters"], cfg)
        c["untrained_ppl"] = math.exp(r["nll"])
        c["untrained_dlogppl"] = r["nll"] - base_nll
        c["params"] = r["params"]
        c["measured_time_ratio"] = r["seconds"] / max(base_sec, 1e-9)
        log(f"[probe]   P{c['prelude']} C{c['coda']} K{c['core_layers']}x{c['iters']}: "
            f"ppl {c['untrained_ppl']:.1f}, saving {100 * c['param_saving']:.0f}%")

    points = load_calibration(cfg.calibration)
    fit = fit_calibration(points)
    err = calibration_error(points)
    xs = [pt["untrained_dlogppl"] for pt in points]
    x_range = (min(xs), max(xs)) if xs else None
    for c in chosen:
        v = verdict(c, fit, cfg, x_range, err)
        c["predicted_trained_ppl_ratio"] = v["predicted_trained_ppl_ratio"]
        c["predicted_range"] = v["predicted_range"]
        c["verdict"] = v["label"]
        c["extrapolated"] = v["extrapolated"]
    # best = most parameters saved among the best verdict class, ties broken by untrained gap
    order = {"worth it": 0, "promising (below calibration)": 1, "worth trying": 2,
             "undetermined (no calibration)": 3, "not worth it": 4}
    chosen.sort(key=lambda c: (order[c["verdict"]], -c["param_saving"] if c["verdict"] != "not worth it" else 0,
                               c["untrained_dlogppl"]))
    best = chosen[0] if chosen else None

    span_redundancy = None
    if best:
        span = range(best["prelude"], best["prelude"] + best["core_layers"] * best["iters"])
        span_redundancy = {
            "mean_angular_distance": sum(stats["angular_distance"][i] for i in span) / len(span),
            "mean_repeat_dnll": sum(abl["repeat_dnll"][i] for i in span) / len(span),
            "mean_skip_dnll": sum(abl["skip_dnll"][i] for i in span) / len(span),
        }
    return {
        "num_layers": N, "params": n_params, "base_ppl": math.exp(base_nll),
        "eval_tokens": sum(x.shape[1] for x in batches), "seconds": time.perf_counter() - t0,
        "probe_config": asdict(cfg), "calibration_fit": fit, "calibration_range": x_range,
        "calibration_points": len(points), "calibration_loo_error": err,
        "layers": {**{k: v for k, v in stats.items() if k != "update_cosine"}, **abl,
                   "adjacent_update_cosine": [stats["update_cosine"][i][i + 1] for i in range(N - 1)]},
        "update_cosine": stats["update_cosine"],
        "candidates": chosen, "best": best, "best_span": span_redundancy,
        "verdict": best["verdict"] if best else "no candidate",
    }


def report_markdown(res: dict[str, Any], model_name: str = "") -> str:
    L = res["layers"]
    b = res["best"]
    out = [f"# Loop probe{': ' + model_name if model_name else ''}", ""]
    if b:
        pr = b["predicted_trained_ppl_ratio"]
        out += [f"**Verdict: {res['verdict'].upper()}**", "",
                f"Recommended configuration: prelude {b['prelude']}, coda {b['coda']}, core {b['core_layers']} "
                f"layers × {b['iters']} iterations (layers {b['prelude']}–{b['prelude'] + b['core_layers'] * b['iters'] - 1}"
                f" looped), {100 * b['param_saving']:.0f}% fewer parameters.",
                f"Original perplexity {res['base_ppl']:.2f}, untrained loop {b['untrained_ppl']:.1f}"
                + (f", estimated after training ≈ {res['base_ppl'] * pr:.1f} (×{pr:.2f})." if pr else ".")]
        rg = b.get("predicted_range")
        if rg:
            out += [f"Indicative range ×{rg[0]:.2f}–×{rg[1]:.2f} (leave-one-out error of the calibration, "
                    f"{res.get('calibration_points', '?')} real training runs)."]
        out += [""]
        if b.get("extrapolated"):
            hi = res["calibration_range"][1]
            out += [f"The untrained gap (Δln ppl {b['untrained_dlogppl']:.2f}) is well above the calibration points "
                    f"(up to {hi:.2f}): the estimate is an extrapolation and can be far off in either direction.", ""]
        if b["verdict"].startswith("promising"):
            lo = res["calibration_range"][0]
            out += [f"The untrained gap (Δln ppl {b['untrained_dlogppl']:.2f}) is well below the calibration points "
                    f"({lo:.2f} and up): a very good sign, but no numeric estimate after training. Training this "
                    "configuration and adding the result to `loopwise/probe_calibration.json` makes the verdict "
                    "reliable in this range.", ""]
    out += ["An estimate, not a guarantee: most reliable for rejecting bad candidates.", "",
            "## Candidates evaluated (loopwise, untrained)", "",
            "| P | C | K×T | param saving | untrained ppl | proxy ΔNLL | weight dispersion | functional sim. "
            "| time vs orig. | est. ppl ratio | verdict |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in res["candidates"]:
        pr = c["predicted_trained_ppl_ratio"]
        out.append(f"| {c['prelude']} | {c['coda']} | {c['core_layers']}×{c['iters']} | {100 * c['param_saving']:.0f}% "
                   f"| {c['untrained_ppl']:.1f} | {c['proxy_dnll']:.2f} | {c['mean_dispersion']:.2f} "
                   f"| {c['functional_similarity']:.2f} | {c['measured_time_ratio']:.2f} "
                   f"| {'%.2f' % pr if pr else '-'}{' (extrapolated)' if c.get('extrapolated') else ''} "
                   f"| {c['verdict']} |")
    out += ["", "## Layer", "", "| layer | angular dist. in→out | relative update | ΔNLL skip | ΔNLL repeat "
            "| update cos with next |", "|---|---|---|---|---|---|"]
    for i in range(res["num_layers"]):
        adj = L["adjacent_update_cosine"][i] if i < res["num_layers"] - 1 else float("nan")
        out.append(f"| {i} | {L['angular_distance'][i]:.3f} | {L['relative_update'][i]:.3f} | {L['skip_dnll'][i]:.3f} "
                   f"| {L['repeat_dnll'][i]:.3f} | {adj:.2f} |")
    out += ["", f"{res['eval_tokens']} calibration tokens, {res['seconds']:.0f} s."]
    return "\n".join(out) + "\n"
