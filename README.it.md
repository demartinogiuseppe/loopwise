# loopwise

*Versione italiana. La versione di riferimento è il [README in inglese](README.md).*

Adattatore generico, in stile PEFT, che trasforma un LLM decoder-only di 🤗 transformers in un
**looped transformer** (profondità ricorrente con pesi condivisi): *prelude* → *core ricorrente* × T → *coda*.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from loopwise import to_looped, LoopConfig, LoopLoraConfig, HaltingConfig

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype="bfloat16")
model = to_looped(base, LoopConfig(
    prelude=4, coda=4, core_layers=4, core_init="average", max_iters=4,
    lora=LoopLoraConfig(r=64, mode="per_iteration", init="svd"),
    halting=HaltingConfig("kl", threshold=1e-3),
))
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
ids = tok("The capital of France is", return_tensors="pt")
out = model.generate(**ids, max_new_tokens=20, num_iters=8)   # più iterazioni a test-time
print(model.loop_stats["iterations"])                          # iterazioni usate per token
model.save_pretrained("qwen-loop", adapter_only=True)
```

Requisiti: Python ≥ 3.10, `torch`, `transformers >= 5` (sviluppato e testato con 5.27), `safetensors`.
Extra: `accelerate`, `datasets` (training), `lm-eval` (benchmark), `peft` (opzionale).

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
accelerate launch scripts/uptrain.py --model Qwen/Qwen2.5-0.5B --prelude 4 --coda 4 --core-layers 4 \
  --core-init average --max-iters 4 --lora-r 64 --lora-init svd --dataset HuggingFaceFW/fineweb-edu \
  --dataset-config sample-10BT --seq-len 1024 --batch-size 8 --grad-accum 4 --steps 2000 --lr 2e-4 \
  --kd-weight 1 --lm-weight 0.1 --bptt-k 2 --bf16 --grad-ckpt --output runs/qwen-loop
```

## Conviene fare il loop? (probe prima del training)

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
- **verdetto** `conviene / da provare / non conviene`: il gap di perplexity senza training viene trasformato in un gap
  previsto dopo il training con un fit lineare (in ln ppl) sui punti di `loopwise/probe_calibration.json` (training
  reali), che usa anche la frazione di parametri tolti: la capacità tolta l'uptraining non la restituisce tutta. Il
  report mostra accanto alla stima un intervallo indicativo (errore leave-one-out, oggi circa ±10%). Aggiungi un
  punto dopo ogni run (con `param_saving` da `probe.json`) per renderlo più affidabile. È una stima: scarta bene i cattivi candidati, non
  garantisce i buoni.

```bash
python scripts/probe.py --model Qwen/Qwen2.5-0.5B --fp16 --extra 4:4:4:4,4:4:8:2 --out results/probe_qwen05
python scripts/probe.py --smoke   # modello random minuscolo, CPU, nessun download
```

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
python scripts/evaluate.py --model Qwen/Qwen2.5-0.5B --checkpoint runs/qwen-loop --iters 1,2,4,8 \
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
da 8 GB, Qwen2.5-1.5B sulla T4 gratuita di Colab, Qwen2.5-3B sulla T4 gratuita di Kaggle. In breve: sui modelli
piccoli il loop risparmia l'8–21% dei parametri con un aumento di perplexity del 4–30%; sul 3B risparmia il 19% con
+19% di perplexity (12,47 contro 10,44 a 5 iterazioni) e, con una sola iterazione, è anche più veloce
dell'originale (×1,27 di perplexity). Il probe aveva previsto ×1,08 per il 3B: il fit sul solo gap senza training sottostimava la perdita quando si toglie
molta parte dei parametri. Ora il fit usa anche la frazione di parametri tolti e, senza il punto del 3B, per il 3B
prevede ×1,19.

Test: `pytest` (231 test, CPU, modelli tiny random di 11 famiglie).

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
- Halting `kl` usa il logit-lens (norm finale + LM head sullo stato del core, senza la coda): costa un proiezione sul
  vocabolario per iterazione.
- Un solo device: `device_map` multi-GPU non è gestito.
- `output_hidden_states` include un elemento per ogni chiamata ai layer, quindi anche le iterazioni del core.
- GPT-2 con `scale_attn_by_inverse_layer_idx=True` non è supportato.
- Lo stato per-forward è nell'istanza: non chiamare lo stesso modello da più thread contemporaneamente.

## Prior art

- Dehghani et al. 2018, *Universal Transformers* (ACT).
- Bae et al. 2024, *Relaxed Recursive Transformers* (init average/stepwise, LoRA per iterazione, early exit).
- Geiping et al. 2025, *Scaling up Test-Time Compute with Latent Reasoning* (prelude/core/coda, input injection,
  cache condivisa).

Differenze di loopwise:
- funziona su qualunque modello HF senza riscriverne il forward (proxy + replay);
- cache per-iterazione esatta e cache condivisa selezionabili, con estensione a più iterazioni a test-time;
- criteri di halting pluggable con early exit che non rompe il batching;
- init SVD che ricostruisce il modello originale.

## Nome precedente: loopify

Fino alla v0.1.0 la libreria si chiamava `loopify`. Il nome *loopwise* dice a cosa serve: loop con giudizio,
prima misuri con il probe se mettere in loop un modello conviene, poi lo converti. Il codice esistente continua a
funzionare: `import loopify` è un alias di `loopwise` (stampa un `FutureWarning`) e `loopwise.loopify` è il vecchio
nome di `loopwise.to_looped`. Adattatori, modelli completi e checkpoint di training salvati non contengono il nome
del pacchetto e si caricano senza modifiche. L'export srotolato ora scrive `loopwise_unroll.json` (gli export
vecchi hanno `loopify_unroll.json`, che è solo un report).

## Struttura

```
loopwise/  config.py  registry.py  core.py  model.py  modules.py  halting.py  training.py  probe.py  unroll.py
scripts/  uptrain.py  evaluate.py  probe.py  unroll.py
tests/    test_equivalence.py  test_cache.py  test_lora.py  test_halting.py  test_save_train.py  test_review_fixes.py
```
