<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/demartinogiuseppe/loopwise/main/assets/logo-wordmark-dark.svg">
    <img alt="loopwise" src="https://raw.githubusercontent.com/demartinogiuseppe/loopwise/main/assets/logo-wordmark-light.svg" height="96">
  </picture>
</h1>

[![PyPI](https://img.shields.io/pypi/v/loopwise)](https://pypi.org/project/loopwise/)
[![Python](https://img.shields.io/pypi/pyversions/loopwise)](https://pypi.org/project/loopwise/)
[![Tests](https://github.com/demartinogiuseppe/loopwise/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/demartinogiuseppe/loopwise/actions/workflows/tests.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](https://github.com/demartinogiuseppe/loopwise/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25337597.svg)](https://doi.org/10.5281/zenodo.25337597)

*Versione italiana. La versione di riferimento è il [README in inglese](README.md).*

Adattatore generico, in stile PEFT, che trasforma un LLM decoder-only di 🤗 transformers in un
**looped transformer** (profondità ricorrente con pesi condivisi): *prelude* → *core ricorrente* × T → *coda*.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/demartinogiuseppe/loopwise/main/assets/architecture-it-dark.svg">
    <img alt="Schema: il testo passa per il prelude (strati iniziali), un core condiviso ripetuto T volte con LoRA per iterazione e la coda (strati finali)" src="https://raw.githubusercontent.com/demartinogiuseppe/loopwise/main/assets/architecture-it-light.svg" width="820">
  </picture>
</p>

Include anche un **probe** che stima in pochi minuti, senza training, se mettere in loop un modello conviene e quali
strati usare, e un **export srotolato** che riporta il modello addestrato a un checkpoint Hugging Face standard
(convertibile in GGUF per llama.cpp).

**In breve.** Il loop conviene di più al crescere del modello. Su Qwen2.5-3B, un loop addestrato per 1000 passi su
una T4 gratuita di Kaggle toglie il 19% dei parametri a ×1,19 di perplexity su WikiText-2, contro ×1,30 per un taglio
simile (−21%) su Qwen2.5-0.5B; con 1 iterazione è anche più veloce dell'originale sulla stessa GPU (43,4 contro
51,6 ms/token, a ×1,27 di perplexity). loopwise non propone un metodo nuovo (vedi [Prior art](#prior-art)): offre un
solo adattatore che funziona su molte famiglie Hugging Face senza riscriverne il codice, e un probe che stima la
perdita dopo il training prima di spendere ore di GPU. Sono singoli run, con una sola ricetta di training e due
modelli da 3B: dettagli nel [README in inglese](README.md#results).

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from loopwise import to_looped, LoopConfig, LoopLoraConfig, HaltingConfig

device = "cuda" if torch.cuda.is_available() else "cpu"
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype="bfloat16").to(device)
model = to_looped(base, LoopConfig(
    prelude=8, coda=10, core_layers=2, core_init="average", max_iters=3,
    lora=LoopLoraConfig(r=64, mode="per_iteration", init="svd"),
    halting=HaltingConfig("kl", threshold=5e-2),
))
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
ids = tok("The capital of France is", return_tensors="pt").to(device)
out = model.generate(**ids, max_new_tokens=20, num_iters=3)   # le iterazioni si possono cambiare a test-time
print(tok.decode(out[0], skip_special_tokens=True))             # loop non addestrato: testo ripetitivo
print(model.loop_stats["iterations"])                          # iterazioni per token, ultimo forward
model.save_pretrained("qwen-loop", adapter_only=True)
```

Un loop non addestrato è molto peggiore del modello originale: va **uptrained** (distillato dall'originale, vedi
[Training](#training-uptraining)) o caricato da un adattatore addestrato. Stato: alpha, codice di ricerca,
addestrato e valutato solo su Qwen2.5-0.5B, 1.5B, 3B, Llama-3.2-1B e Ministral 3 3B.

## Installazione

Solo la libreria (`to_looped`, `LoopedModel`, `loopwise.probe`, `loopwise.unroll`):

```bash
pip install loopwise
```

Ultima versione in sviluppo: `pip install git+https://github.com/demartinogiuseppe/loopwise`.

Gli script usati più sotto (`scripts/probe.py`, `uptrain.py`, `evaluate.py`, `unroll.py`, `sweep_init.py`) non
vengono installati da pip: clona il repository e lanciali dalla sua cartella.

```bash
git clone https://github.com/demartinogiuseppe/loopwise
cd loopwise
pip install -e ".[train,eval,dev]"   # [train] accelerate, datasets; [eval] datasets, lm-eval; [dev] pytest, peft
python scripts/probe.py --smoke      # modello random minuscolo su CPU, nessun download: verifica l'installazione
pytest                               # facoltativo, circa 15 s su CPU
```

Requisiti: Python ≥ 3.10, `torch >= 2.6`, `transformers >= 5.10` (sviluppato e testato con 5.27), `safetensors`,
`huggingface_hub`. Gli script scaricano modelli e WikiText dall'Hugging Face Hub; i modelli gated (Llama) richiedono
`HF_TOKEN`.

**GPU:** su Windows `pip` installa un `torch` solo CPU e tutto gira sulla CPU senza avvisi. Controlla con
`python -c "import torch; print(torch.cuda.is_available())"`. Installa torch CUDA da
[pytorch.org](https://pytorch.org/get-started/locally/) **prima** di loopwise; se c'è già la versione CPU, pip
risponde "Requirement already satisfied", quindi indica la versione, ad esempio
`pip install torch==2.14.1+cu126 --index-url https://download.pytorch.org/whl/cu126` (provato su RTX 2070 SUPER,
Windows). L'avviso di `save_pretrained(..., adapter_only=True)` sui pesi del core non salvati è innocuo se non hai
allenato il core (`--train-core`).

Due adattatori addestrati, descritti nel README in inglese, sono pubblicati su Hugging Face:

- [gdm32569/loopwise-qwen2.5-0.5b](https://huggingface.co/gdm32569/loopwise-qwen2.5-0.5b) (P8 C10, K2×3), licenza Apache 2.0.
- [gdm32569/loopwise-qwen2.5-3b](https://huggingface.co/gdm32569/loopwise-qwen2.5-3b) (P14 C12, K2×5), Qwen Research
  License, **solo uso non commerciale**.

Si caricano con `LoopedModel.from_pretrained("gdm32569/loopwise-qwen2.5-0.5b")`; per un adattatore allenato da te
passa la sua cartella.

## Come funziona

Nessuna reimplementazione del forward di nessuna famiglia e nessun monkey-patch globale.

1. **Discovery dell'architettura** (`loopwise/registry.py`). Un registro estendibile mappa `model_type` → percorso
   dello stack decoder e della norm finale (Llama, Mistral, Qwen2/3, Gemma 1/2/3, Phi, Phi-3, GPT-2, GPT-NeoX, OLMo,
   Granite, ...). Per i modelli non registrati un'euristica trova la `ModuleList` omogenea più grande di lunghezza
   `num_hidden_layers` e la norm finale (`norm`, `ln_f`, `final_layernorm`, ...). Nuove famiglie:
   `register_architecture(ArchitectureSpec(...), "my_type")`.
2. **Partizione.** Gli N layer diventano `prelude` (primi P), uno span centrale di M = N−P−C layer sostituito da un
   core di K layer, e `coda` (ultimi C). Inizializzazione del core (`core_init`):
   `subset` (K layer contigui esistenti, `core_start`), `lower`, `stepwise` (un layer ogni M/K) e `average`
   (media dei layer che verrebbero legati, come in Relaxed Recursive Transformers).
3. **Proxy nel ModuleList.** I layer del core vengono sostituiti da `CoreProxy`. Il forward originale del modello
   (embedding, RoPE, maschere per ogni tipo di attenzione, norm finale, LM head, `generate()`) resta intatto.
   All'iterazione 0 ogni proxy esegue il suo layer e *registra* la chiamata. L'ultimo proxy poi riesegue il core per
   le iterazioni successive cambiando solo l'hidden state. Quindi **posizioni/RoPE non avanzano** tra iterazioni e
   ogni layer riceve sempre la maschera del proprio tipo (causale, sliding window, chunked).
4. **Input injection** (`injection`): `none`, `add`, `linear` (`W[h;e]`, init `[I,0]`) e `gated`
   (`h + tanh(g)·W[h;e]`, g=0). `e` è l'output del prelude. Lo stato iniziale (`state_init`) è `embed` (h₀=e),
   `zeros` o `noise`. Tutte le varianti sono l'identità all'init: **con `max_iters=1` e il core uguale allo span
   centrale, i logit coincidono con l'originale** (test su 11 famiglie, eager e sdpa, con left padding).
5. **KV cache** (`cache_strategy`). I moduli di attenzione indirizzano la cache tramite `layer_idx`. Per l'iterazione
   t il controller punta temporaneamente i layer del core a uno slot dedicato.
   - `per_iteration`: uno slot per (iterazione, layer del core). Il decoding incrementale è **esattamente uguale** al
     ricalcolo completo (testato, anche oltre la sliding window). Memoria del core × T.
   - `shared` (stile Geiping): un solo slot per layer del core. Prima di ogni iterazione extra lo slot viene
     riportato allo stato precedente, così in cache resta il K/V dell'ultima iterazione. Memoria come il modello
     originale, risultato approssimato.
   - Più iterazioni a test-time di quelle viste in cache: i nuovi slot partono da una copia dello slot più profondo
     esistente.
   - Compatibile con `generate()`, `DynamicCache` (anche lazy), beam search e left padding.
6. **Halting adattivo per token** (`HaltingConfig`). Criteri pluggable (`register_halting`):
   - `convergence`: ‖hₜ−hₜ₋₁‖/‖hₜ₋₁‖ < soglia.
   - `kl`: KL tra le distribuzioni logit-lens di iterazioni successive.
   - `act`: halting head appresa, ACT con ponder cost esposto in `loop_stats["ponder_cost"]`.

   I token fermi congelano lo stato (update mascherato) e il batch resta denso. Quando tutti i token del batch si
   sono fermati il loop si interrompe e il calcolo si risparmia davvero (in decoding significa per sequenza).
   `min_iters` è rispettato da tutti i criteri.
7. **LoRA sul core** (`LoopLoraConfig`): `per_iteration` (adapter indipendenti per iterazione), `shared` o `both`,
   anche su `Conv1D` (GPT-2).
   - `init="svd"` inizializza l'adapter dell'iterazione t con la SVD troncata della differenza tra il layer originale
     che quell'iterazione sostituisce e il peso condiviso. A rango pieno il modello looped **ricostruisce l'originale**
     (testato).
   - La LoRA di `peft` si può applicare sopra (`peft.get_peft_model(model.base_model, ...)`, testato) come LoRA
     condivisa. La LoRA per iterazione è implementata in loopwise perché peft non ha routing degli adapter per chiamata.

## Training (uptraining)

`scripts/uptrain.py` (accelerate):
- distillazione dal modello originale (KL sui logit, temperatura) + LM loss;
- `n_iters` campionato per batch (uniforme o log-normal Poisson come Geiping);
- truncated BPTT sulle ultime k iterazioni (`--bptt-k`): il prelude riceve comunque gradiente tramite l'injection;
- gradient checkpointing compatibile con la LoRA per iterazione;
- bf16;
- ponder cost per ACT.

Opzioni per allenare meglio con poca GPU:
- `--hidden-kd final|trajectory`: distillazione anche degli stati interni. Con `final` l'output del core deve
  imitare lo stato del teacher all'ingresso della coda. Con `trajectory` lo stato dopo l'iterazione t su n deve
  imitare quello del teacher alla profondità proporzionale `P + round((t+1)·M/n)` dello span sostituito. È un
  segnale denso per ogni iterazione, ed è zero esatto quando l'init SVD ricostruisce l'originale (testato).
- `scripts/sweep_init.py`: confronta la perplexity di più configurazioni di partenza (core 4×4 o 8×2, average,
  stepwise o subset, con o senza LoRA SVD) prima di spendere ore di training.

Di default si allenano solo i parametri del loop (injection, LoRA, halting). Con `--train-core` si allena anche il core.

```bash
# ricetta usata per i risultati (entra in 8 GB per Qwen2.5-0.5B; --fp16 su GPU senza bf16, es. RTX 20xx e T4)
accelerate launch scripts/uptrain.py --model Qwen/Qwen2.5-0.5B --prelude 8 --coda 10 --core-layers 2 \
  --core-init average --max-iters 3 --lora-r 64 --lora-init svd --seq-len 512 --batch-size 2 --grad-accum 16 \
  --steps 1000 --lr 2e-4 --warmup 100 --kd-weight 1 --lm-weight 0.1 --hidden-kd trajectory --hidden-weight 1.0 \
  --bptt-k 2 --fp16 --grad-ckpt --save-every 200 --resume --output runs/qwen-loop-p8c10
```

## Conviene fare il loop? (probe prima del training)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/demartinogiuseppe/loopwise/main/assets/probe-it-dark.svg">
    <img alt="Schema: il probe misura ridondanza e tolleranza, classifica le divisioni prelude/core/coda, prova i loop migliori senza training e prevede la perplexity dopo il training (±18% circa, fit su 11 training reali), poi dà un verdetto" src="https://raw.githubusercontent.com/demartinogiuseppe/loopwise/main/assets/probe-it-light.svg" width="820">
  </picture>
</p>

`scripts/probe.py` stima in pochi minuti, **senza training e a pesi congelati**, se mettere in loop un modello vale la
pena e quali layer conviene usare:

- **ridondanza**: distanza angolare tra ingresso e uscita di ogni layer, norma relativa dell'update, coseno tra gli
  update di layer diversi (layer che spingono il residual stream nella stessa direzione si prestano a condividere i
  pesi), dispersione dei pesi rispetto alla media dei layer che `average` legherebbe insieme;
- **tolleranza**: aumento di NLL saltando ogni layer (importanza) o ripetendolo due volte con gli stessi pesi
  (l'operazione base di un loop);
- **candidati**: tutte le partizioni prelude P / coda C / core K × T (a profondità costante, K·T = M) ordinate con un
  proxy economico (Σ ΔNLL_skip × dispersione); le migliori per ogni T vengono davvero loopificate (senza training) e
  ne misura perplexity, parametri risparmiati, tempo e costo KV cache;
- **verdetto** `worth it / worth trying / not worth it` (conviene / da provare / non conviene; il report del probe è in inglese): il gap di perplexity senza training viene trasformato in un gap
  previsto dopo il training con un fit lineare (in ln ppl) sui punti di `loopwise/probe_calibration.json` (training
  reali), che usa anche la frazione di parametri tolti: la capacità tolta l'uptraining non la restituisce tutta. Il
  report mostra accanto alla stima un intervallo indicativo (errore leave-one-out, oggi circa ±18%; se il gap senza training è molto sopra tutti i punti di calibrazione la stima è segnata come estrapolazione). Aggiungi un
  punto dopo ogni run (con `param_saving` da `probe.json`) per renderlo più affidabile. Previsioni e misure di ogni
  run, errori compresi, con il test del rumore da seed e due posizioni del loop sbagliate apposta, sono in
  [`results/predicted_vs_measured.md`](https://github.com/demartinogiuseppe/loopwise/blob/main/results/predicted_vs_measured.md). È una stima: scarta bene i cattivi candidati, non
  garantisce i buoni.

```bash
python scripts/probe.py --model Qwen/Qwen2.5-0.5B --fp16 --extra 4:4:4:4,4:4:8:2 --out results/probe_qwen05
python scripts/probe.py --smoke   # modello random minuscolo, CPU, nessun download
```

Se il gap senza training è molto sotto il punto di calibrazione più piccolo, il verdetto è
`promising (below calibration)` (promettente) e non viene data una stima numerica. Il risparmio di parametri del probe conta
solo gli strati tolti, non i parametri LoRA e di injection aggiunti per il training: per Qwen P8C10 il probe dice
12%, la tabella dei risultati −10% con LoRA r=64. L'avviso "Token indices sequence length is longer..." durante
la tokenizzazione di WikiText è innocuo. Anche gli altri script hanno un
`--smoke` senza download: `accelerate launch scripts/uptrain.py --smoke --output /tmp/smoke`,
`python scripts/evaluate.py --smoke`, `python scripts/unroll.py --smoke --out /tmp/smoke-unrolled`.

Output: `probe.md` (verdetto, tabella candidati, tabella per layer) e `probe.json`. Da Python:
`from loopwise import probe, ProbeConfig; probe(model, ids, ProbeConfig(iters=(2, 4)))`.

## Valutazione

`scripts/evaluate.py` confronta tre varianti:
- `original`;
- `reduced`: stessa partizione, 1 iterazione, senza LoRA. È il modello non-looped a pari parametri;
- `looped`: checkpoint o loopwise non allenato.

Metriche:
- perplexity WikiText-2 al variare delle iterazioni a test-time;
- ms e memoria di picco per token generato;
- distribuzione delle iterazioni per token con halting;
- lm-eval-harness (`--lm-eval arc_easy,arc_challenge,hellaswag,gsm8k,mmlu --lm-eval-limit N`). Il modello passato
  a `HFLM` è il `base_model` già loopificato, quindi qualunque tool HF funziona.

Output in `results.json` e `results.md`.

```bash
python scripts/evaluate.py --model Qwen/Qwen2.5-0.5B --checkpoint runs/qwen-loop-p8c10 --iters 1,2,4,8 \
  --halting kl --halting-threshold 1e-3 --lm-eval arc_easy,hellaswag --lm-eval-limit 500 --out results/qwen
```

## Esportazione srotolata (modello Hugging Face standard)

`scripts/unroll.py` (API: `loopwise.unroll`) trasforma un modello in loop addestrato in un modello Hugging Face
normale: il core ripetuto `T` volte diventa `K*T` strati veri, uno per ogni iterazione, ciascuno con i LoRA della
sua iterazione fusi nei pesi. Il risultato ha l'architettura del modello base con `P + K*T + C` strati, si carica
con `AutoModelForCausalLM.from_pretrained` senza loopwise ed è un checkpoint come gli altri della sua famiglia,
quindi adatto alla conversione GGUF di llama.cpp (passo successivo, non incluso).

- **Occupa più spazio del modello in loop**: il core è salvato una volta per iterazione. Per Qwen2.5-0.5B P8C10
  K2x3 il modello srotolato ha 24 strati come l'originale, quindi circa la stessa dimensione dell'originale.
- **Exact vs approssimato**: con `--injection none` in training (o gate ancora a zero) l'export è esatto.
  L'iniezione `gated`/`linear`/`add` addestrata rimette l'uscita del prelude in ogni iterazione e gli strati
  standard non possono farlo: serve `--injection drop`, che la toglie. Lo script confronta subito modello in loop
  e srotolato (KL, accordo top-1, perplexity) e salva i numeri in `loopwise_unroll.json`.
- Numero di iterazioni fisso (default `max_iters` del run); l'halting adattivo non esiste nel modello srotolato.

```bash
python scripts/unroll.py --model Qwen/Qwen2.5-0.5B --checkpoint runs/qwen-loop-p8c10-long \
  --injection drop --dtype bfloat16 --eval-tokens 100000 --out exports/qwen-p8c10-unrolled
```

## Risultati

I risultati misurati, lo stato di verifica e i limiti sono nel [README in inglese](README.md#results), che è la
versione di riferimento, con la GPU usata per ciascun modello: Qwen2.5-0.5B e Llama-3.2-1B su una RTX 2070 SUPER
da 8 GB, Qwen2.5-1.5B sulla T4 gratuita di Colab, Qwen2.5-3B e Ministral 3 3B sulla T4 gratuita di Kaggle. In breve: sui modelli
piccoli il loop risparmia l'8–21% dei parametri con un aumento di perplexity del 4–30%; sul 3B risparmia il 19% con
+19% di perplexity (12,47 contro 10,44 a 5 iterazioni) e, con una sola iterazione, è anche più veloce
dell'originale (×1,27 di perplexity). Il run sull'1.5B (P4C4 K10×2, non scelto con il probe) ha tagliato di più
(−27% dei parametri) e perso molto di più (×1,76). Il probe aveva previsto ×1,08 per il 3B: il fit sul solo gap senza training sottostimava la perdita quando si toglie
molta parte dei parametri. Ora il fit usa anche la frazione di parametri tolti e, senza il punto del 3B, per il 3B
prevede ×1,19. Su Ministral 3 3B (famiglia Mistral, fuori dalla calibrazione) il probe aveva previsto ×1,30
(intervallo ×1,19–×1,43) prima del training: misurato ×1,20 togliendo il 19% dei parametri, dentro l'intervallo ma
sul bordo basso. È un solo run: un primo controllo, non la prova che il probe regga su ogni famiglia.

Test: `pytest` (235 test, CPU, modelli tiny random di 11 famiglie).

## Limiti noti

- Supportata solo `DynamicCache` (anche sliding window). `StaticCache` viene rifiutata con un errore esplicito per
  T > 1.
- **Early exit + cache `per_iteration`**: quando tutto il batch si ferma all'iterazione e, gli slot e..T−1 ricevono
  una copia del K/V dell'ultima iterazione eseguita. In un forward completo, invece, quei token avrebbero continuato
  a essere ricalcolati (congelati) finché altri token del batch erano attivi. Quindi con halting il decoding con
  cache è approssimato e dipende dalla composizione del batch. Senza halting è esatto.
- La cache `shared` è un'approssimazione per costruzione (i token passati espongono solo il K/V dell'ultima
  iterazione).
- `average`/`stepwise` con LoRA SVD: norm e bias differiscono tra layer e non vengono adattati per iterazione. La
  ricostruzione è esatta solo se coincidono (es. Llama all'init).
- Halting `kl` usa il logit-lens (norm finale + LM head sullo stato del core, senza la coda): costa una proiezione sul
  vocabolario per iterazione.
- Un solo device: `device_map` multi-GPU non è gestito.
- `output_hidden_states` include un elemento per ogni chiamata ai layer, quindi anche le iterazioni del core.
- GPT-2 con `scale_attn_by_inverse_layer_idx=True` non è supportato.
- Lo stato per-forward è nell'istanza: non chiamare lo stesso modello da più thread contemporaneamente.

## Prior art

loopwise non introduce un metodo nuovo per mettere in loop un modello. Convertire un modello pre-addestrato in uno
in loop o a pesi condivisi è già stato fatto, e la maggior parte delle tecniche usate qui viene dai lavori
elencati sotto. Il contributo di loopwise è di ingegneria: un solo adattatore che funziona su molte famiglie
Hugging Face senza riscriverne il forward, cache KV per iterazione esatta, halting intercambiabile, export
srotolato, e un probe che stima la perplexity dopo il training con una calibrazione su run reali (pochi punti,
vedi il [README in inglese](README.md#probe-calibration)).

Looped transformer / profondità ricorrente:

- Dehghani et al. 2018, *Universal Transformers* ([arXiv:1807.03819](https://arxiv.org/abs/1807.03819)): blocco
  condiviso ripetuto, adaptive computation time (il nostro halting `act`).
- Geiping et al. 2025, *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach*
  ([arXiv:2502.05171](https://arxiv.org/abs/2502.05171)): prelude / core ricorrente / coda, input injection,
  iterazioni casuali in training, cache condivisa.

Conversione di modelli pre-addestrati:

- Bae et al. 2024, *Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA*
  ([arXiv:2410.20672](https://arxiv.org/abs/2410.20672)): il lavoro più vicino. Init del core per media o
  stepwise, LoRA per iterazione inizializzata con la SVD del residuo, distillazione dal modello originale, early
  exit. Init, LoRA e ricetta di training di loopwise vengono da qui.
- McLeish et al. 2025, *Teaching Pretrained Language Models to Think Deeper with Retrofitted Recurrence*
  ([arXiv:2511.07384](https://arxiv.org/abs/2511.07384)): prelude / core / coda costruiti dagli strati di modelli
  pre-addestrati, tra cui Llama-3.2-1B.
- Koishekenov et al. 2025, *Encode, Think, Decode* ([arXiv:2510.07358](https://arxiv.org/abs/2510.07358)):
  sceglie gli strati centrali da ripetere in OLMo 2.
- Marchenko et al. 2026, *Closing the Loop: Practical Training Recipes for Looped Language Models*
  ([arXiv:2610.00673](https://arxiv.org/abs/2610.00673)).
- Zhao et al. 2026, *Unlocking the Power of Loops in Pretrained LLMs with Loop Residuals* (LoopRes,
  [arXiv:2611.31094](https://arxiv.org/abs/2611.31094)).
- Chen et al. 2026, *UpLoop: Upcycling Large Language Models with Gated Loop*
  ([arXiv:2610.25004](https://arxiv.org/abs/2610.25004)): gate sul ramo residuo, simile alla nostra injection
  `gated`.
- Mikaelyan et al. 2025, *DeltaLLM* ([arXiv:2501.18596](https://arxiv.org/abs/2501.18596)) e Wang et al. 2025,
  *SHARP* ([arXiv:2502.07832](https://arxiv.org/abs/2502.07832)): pesi condivisi più correzioni a basso rango per
  comprimere, senza ripetere il calcolo.
- [open-loopify](https://github.com/tongyao-zhu/open-loopify) (Apache-2.0): ripete uno span di strati di Qwen3
  per aggiungere calcolo a parità di parametri ed esporta un checkpoint srotolato per Transformers e vLLM. Codice
  diverso con nome simile; l'export srotolato di loopwise è scritto in modo indipendente.

Ridondanza degli strati e scelta del loop senza training:

- Men et al. 2024, *ShortGPT* ([arXiv:2403.03853](https://arxiv.org/abs/2403.03853)) e Gromov et al. 2024,
  *The Unreasonable Ineffectiveness of the Deeper Layers* ([arXiv:2403.17887](https://arxiv.org/abs/2403.17887)):
  le misure di somiglianza e distanza angolare tra strati usate dal probe.
- Sukthanker e Cameron 2026, *There Is No Free Loop* ([arXiv:2610.42030](https://arxiv.org/abs/2610.42030)):
  valuta anche loro configurazioni di loop non addestrate prima del training, per scegliere dove mettere il loop.

## Struttura

```
loopwise/  config.py  registry.py  core.py  model.py  modules.py  halting.py  training.py  probe.py  unroll.py
scripts/  uptrain.py  evaluate.py  probe.py  unroll.py  sweep_init.py
tests/    suite pytest (CPU, modelli tiny random)
results/  run misurati e report del probe
```

## Sicurezza

Adattatori e modelli loop completi sono salvati in `safetensors` (solo tensori, nessun codice). Caricarne uno
ricevuto da altri non esegue codice: i nomi letti dai suoi file di configurazione vengono controllati, le voci di
codice personalizzato (`auto_map`) sono ignorate e i checkpoint di training (`ckpt.pt`) si aprono con
`torch.load(weights_only=True)`. Il modello base indicato nel `loop_config.json` di un adattatore viene scaricato
dall'Hub: controlla quale modello è prima di caricare un adattatore di provenienza sconosciuta, e non passare mai
`trust_remote_code=True` in quel caso. Per segnalare una vulnerabilità vedi
[SECURITY.md](https://github.com/demartinogiuseppe/loopwise/blob/main/SECURITY.md).

## Contribuire e citare

Segnalazioni di bug, risultati su nuovi modelli e pull request sono benvenuti: vedi [CONTRIBUTING.md](https://github.com/demartinogiuseppe/loopwise/blob/main/CONTRIBUTING.md)
(in inglese). Le modifiche tra le versioni sono in [CHANGELOG.md](https://github.com/demartinogiuseppe/loopwise/blob/main/CHANGELOG.md). Per citare loopwise usa
[CITATION.cff](https://github.com/demartinogiuseppe/loopwise/blob/main/CITATION.cff) (pulsante "Cite this repository" su GitHub). Ogni release è archiviata su Zenodo: il DOI
[10.5281/zenodo.25337597](https://doi.org/10.5281/zenodo.25337597) punta sempre all'ultima versione.
Anche il report tecnico sul probe e la sua calibrazione, *loopwise: predicting before training whether looping a pretrained LLM pays off* (in inglese), è su Zenodo:
[doi:10.5281/zenodo.25338130](https://doi.org/10.5281/zenodo.25338130) (PDF, CC BY 4.0).

## Licenza

Apache License 2.0, vedi [LICENSE](https://github.com/demartinogiuseppe/loopwise/blob/main/LICENSE). Gli adattatori
addestrati derivano dai loro modelli base e sono soggetti anche alla licenza del modello base (es. Qwen2.5-0.5B:
Apache 2.0; Qwen2.5-3B: Qwen Research License, solo uso non commerciale; Llama 3.2: Llama 3.2 Community License).
