# PolyVL

PolyVL integrates four task specialists built on a frozen **InternVL3-2B** checkpoint. **LAYA** routes ordinary chat between the base model and the deepfake specialist. The deep-thinking switch, anomaly workspace, and portfolio workspace select their own specialist paths.

| Task | What it does | Weights |
|---|---|---|
| `general` | Everyday chat, definitions, coding | bare base, no adapter |
| `reasoning` | Logic puzzles, deductions, "A or B?" decisions | LoRA r=64 on the base |
| `anomaly` | Tennessee Eastman (TEP) fault root-cause analysis | LoRA r=16 on the base |
| `deepfake` | Real or fake verdict for a face image, with forensic reasoning | dedicated wrapper (own backbone, LLM + vision LoRA, classifier heads) |
| `finance` / `internvl3_state_rl` | Nifty 49 Equities Portfolio RL trading & allocation | LoRA on the base (`adapters/internvl3_state_rl`) |

The web UI has three workspaces:

- **Chat**: LAYA chooses between the base model and deepfake detection. The deep-thinking switch selects the reasoning adapter. Each reply shows which model answered and whether it was just loaded.
- **Anomaly detection**: replays a TEP test-set run, detects the fault, and asks the anomaly adapter for a root-cause report. You can ask follow-up questions about the incident.
- **Finance portfolio**: interactive multi-mode paper trading environment evaluating 49 Nifty equities with the state-aware InternVL3-2B + LoRA RL adapter. Supports Benchmark Replay (Jan 2025 – Jan 2026), 2026 YTD History Replay, and Live Real-Time Market trading with persistent JSON ledger.

## Domain repositories and model weights

This repository integrates four task specialists. Their training and evaluation code lives in the domain repositories below. The Hugging Face releases provide the corresponding adapter packages for InternVL3-2B.

| Domain | GitHub code | Hugging Face adapter |
|---|---|---|
| Deepfake detection | [LY_C68](https://github.com/git-push-kar/LY_C68) | [PolyVL-deepfake-lora](https://huggingface.co/Pushkarrrr15151/PolyVL-deepfake-lora) (gated, manual approval) |
| Industrial anomaly detection and fault reporting | [C68-Anomaly](https://github.com/git-push-kar/C68-Anomaly) | [PolyVL-tep-report-lora](https://huggingface.co/Pushkarrrr15151/PolyVL-tep-report-lora) |
| Logical reasoning | [C68-LR](https://github.com/git-push-kar/C68-LR) | [PolyVL-logic-lora](https://huggingface.co/Pushkarrrr15151/PolyVL-logic-lora) |
| Simulated portfolio allocation | [C68-FinanceRL](https://github.com/git-push-kar/C68-FinanceRL) | [PolyVL-finance-lora](https://huggingface.co/Pushkarrrr15151/PolyVL-finance-lora) |

- **Chat router:** [Router code](https://github.com/parth1056/Router) and the [PolyVL-router-laya checkpoint](https://huggingface.co/Pushkarrrr15151/PolyVL-router-laya).
- **Industrial diagnosis comparison:** [PolyVL-tep-protocol-a-lora](https://huggingface.co/Pushkarrrr15151/PolyVL-tep-protocol-a-lora) is the stand-alone classifier adapter evaluated alongside the reporting pipeline.

## Custom datasets

| Hugging Face dataset | Contents | License |
|---|---|---|
| [PolyVL-router-requests](https://huggingface.co/datasets/Pushkarrrr15151/PolyVL-router-requests) | 2,500 reviewed synthetic requests for routing between general chat and image authenticity checks, with provenance and review decisions. | CC BY 4.0 |
| [PolyVL-tep-report-distill](https://huggingface.co/datasets/Pushkarrrr15151/PolyVL-tep-report-distill) | Tennessee Eastman Process incident evidence paired with teacher-generated fault reports and follow-up answers. | CC BY 4.0 |

---

## Architecture

PolyVL integrates four independently trained specialists around a frozen **InternVL3-2B** checkpoint. The backbone contains the **InternViT-300M** vision encoder, an **MLP projector** that maps visual features into the language model's input space, and the **Qwen2.5-1.5B** language model. Text-only tasks use the language path. Both general visual chat and image forensics use the vision path.

A specialist package defines its own input preparation, LoRA weights, and output processing. Some packages also include learned modules outside the backbone, such as the deepfake classifier or the industrial anomaly detector. For a targeted matrix, LoRA computes `W_eff = W_base + (alpha / r) * U @ V`. The pretrained weights stay frozen, and the runtime attaches or detaches the adapter without merging it into the base checkpoint. Packages must match the checkpoint revision, tokenizer, preprocessing, PEFT target modules, and any required heads.

The shared checkpoint defines which weights the packages target. In the demo, the normal inference service reuses a loaded backbone for chat and text adapters, while the image-forensics package instantiates a dedicated wrapper around the same base checkpoint. The portfolio workspace has its own policy and execution code.

### Request dispatch

```mermaid
flowchart TB
    UI["PolyVL web UI"]
    UI --> CHAT["Chat: message and optional image"]
    UI --> MON["Anomaly: select a TEP run"]
    UI --> FIN["Finance: advance or rebalance a paper account"]
    CHAT --> SWITCH{"Deep thinking enabled?"}
    SWITCH -->|Yes| LR["Logical-reasoning adapter"]
    SWITCH -->|No| STATE["Resolve attachment and saved analysis"]
    STATE --> ROUTER{"Fine-tuned LAYA: BASE or DEEPFAKE"}
    ROUTER -->|BASE| BASE["Unadapted InternVL3-2B"]
    ROUTER -->|DEEPFAKE with a usable image| DF["Dedicated deepfake wrapper"]
    MON --> DIAG["Detector, evidence synthesis, and diagnosis"]
    DIAG --> RCA["Fault-report adapter"]
    FIN --> POLICY["State-aware portfolio policy"]
    POLICY --> PAPER["Paper execution and account update"]
    LR --> SSE["Streaming answer or report"]
    BASE --> SSE
    DF --> SSE
    RCA --> SSE
    SSE --> UI
    PAPER --> UI
```

| Entry point | Dispatch rule | Result |
|---|---|---|
| Chat, `POST /chat/stream` | Fine-tuned LAYA selects `BASE` or `DEEPFAKE` for ordinary chat turns. | General text or visual answer, or an authenticity verdict and supporting evidence. |
| Chat with `deep_thinking=true` | The explicit switch selects the logical-reasoning adapter directly. | Parsed reasoning and final answer. |
| Anomaly, `POST /anomaly/run` and `POST /anomaly/reason` | The workspace runs detection and diagnosis first, then requests reporting from structured incident evidence. The report endpoint retains the existing zero-shot router. | Detection timeline and diagnosis as JSON, then a streamed report or follow-up. |
| Finance, `/finance/paper/*` | The selected paper account and market mode supply the state to the finance policy. | Decision record, simulated trades, and updated account snapshot. |
| Research, `POST /route/laya/predict` | The separate zero-shot `LayaRouter` supports `deepfake`, `anomaly`, `reasoning`, and `general`. | A stream with routing and generation receipts. |

### Chat state and binary routing

The fine-tuned LAYA checkpoint (`models/laya_router`, loaded by `router/trained_router.py`) uses a ModernBERT-large encoder and a typed-choice head. `router/conversations.py` resolves the active image, validates attachment availability and format, and retrieves any saved forensic result. The decision input has five fields:

```json
{
  "message": "...",
  "assets": [],
  "active_image_id": null,
  "last_analysis": null,
  "history": []
}
```

The classifier scores the message and trusted metadata. The selected inference path receives any required image pixels. The demo keeps `history: []` for the LAYA decision and uses the saved transcript for generation context. Each turn resolves one image. A new upload or explicit image ID takes priority. An implicit follow-up can use the active image within six transcript entries of the upload, and a later turn can select an earlier image through an explicit reference. For a follow-up with a saved image, the demo can score the request with and without attachment metadata. An image-conditioned `DEEPFAKE` decision at probability 0.50 or higher can dispatch the image when it remains available and supported.

For example, **Describe this image** uses `BASE`, **Check whether this image is a deepfake** can invoke `DEEPFAKE`, and **Explain your earlier verdict** can use `BASE` with the saved forensic record. The server can reuse the original verdict, per-face scores, hotspots, and spectral evidence when generating a follow-up. It persists chat turns and forensic results in `data/chat_history.sqlite3` by default. `FINAL_CHAT_DB` overrides the database path. The **Conversations** sidebar reopens saved transcripts, images, and analysis records. Routing scores, token-budget information, and model-selection receipts are available in the stream and in `logs/chat_runs.jsonl`.

### Four specialist pipelines

| Specialist | Input preparation | Learned components | Decision and output |
|---|---|---|---|
| Deepfake detection | Resolve the active image, detect faces with YOLOv8, and select whole-image or per-face crops. | Vision LoRA (`r=16`), language LoRA (`r=64`), and a classifier combining visual and frequency features. | The classifier supplies `p(FAKE)` and the verdict. The language branch uses the visual tokens and classifier telemetry to explain it. |
| Industrial monitoring | Replay 52 TEP process variables. An LSTM autoencoder and CVA/DPCA residual statistics identify anomalous windows. The system builds event evidence and runs a boosted-tree diagnosis with an open-set outcome. | A normal-operation detector, a diagnosis classifier, and a supervised report-writer LoRA (`r=16`). | The numerical pipeline supplies the diagnosis. The adapter turns that diagnosis and sensor evidence into an operator report or follow-up. |
| Logical reasoning | Format the question and premises with the reasoning package's prompt. | Supervised language LoRA (`r=64`) trained on solver-verified and proof-derived targets with instruction rehearsal. | Parse the generated reasoning and answer fields. |
| Portfolio allocation | Render current cash, holdings, and per-stock features such as recent returns, volatility, price, and affordable shares for 49 equities. | Deployed stage F language LoRA (`r=16`) on attention and the output head, trained with a simulated reward. | Convert grade probabilities into stock scores, select up to 15 names, apply allocation and turnover rules, and simulate whole-share orders. |

#### Deepfake detection

```mermaid
flowchart LR
    IMG["Selected image"] --> FACE["YOLOv8-face and crop selection"]
    FACE --> VISION["InternViT with vision LoRA"]
    FACE --> FFT["2-D FFT and frequency CNN"]
    VISION --> VF["Class token and attention pooling"]
    VF --> HEAD["Classifier head"]
    FFT --> HEAD
    HEAD --> SCORE["Per-face fake probability and verdict"]
    SCORE --> AGG["Image verdict from maximum fake score"]
    HEAD --> PREFIX["Verdict, spectral ratio, and hotspots"]
    VISION --> PROJECT["Visual tokens through MLP projector"]
    PREFIX --> LM["Qwen language model with forensic LoRA"]
    PROJECT --> LM
    LM --> EXPLAIN["Forensic rationale"]
    AGG --> RECORD["Stream and persist the forensic result"]
    EXPLAIN --> RECORD
```

A lone face covering at least 5% of the image uses the whole-image path. For a group photo or a smaller single face, the crop path adds 30% context before squaring the crop. Face boxes below the 96-pixel cutoff are marked too small for judgment. If the detector finds no faces, the pipeline uses the whole image and records that condition. The classifier combines the InternViT class token, attention-pooled patch tokens, and a frequency embedding from a 2-D FFT. For images scored per face, the demo uses the maximum fake probability for the image verdict and prioritizes the highest-scoring face for the detailed explanation.

#### Industrial monitoring

The replay engine groups anomalous windows into incidents and builds an evidence record with sensor deviations, onset order, and relevant process context. The diagnosis stage supplies a fault label or an open-set outcome. The writer receives the structured evidence and fixed diagnosis in its prompt and generates the report. This lets the UI show the diagnosis, supporting sensor evidence, and generated explanation as separate fields.

#### Logical reasoning

The deep-thinking control activates the logical-reasoning LoRA for the current chat turn. The prompt carries the premises and question into the language model. The response parser extracts the final answer alongside the reasoning text for display.

#### Portfolio allocation

The portfolio API prepares a text snapshot from the simulated account and market data. The stage F policy reads the language model's probabilities for grades `A` through `G` at each stock's grade position. The policy maps those probabilities to scores, projects selected scores into target weights, and applies its turnover rules. The paper execution engine converts the targets into whole-share orders under the account's cash and fee constraints. Replay and live-quote modes both operate on a simulated account. The live paper-trading mode saves cash, positions, fees, and decision records in its local JSON ledger.

### Adapter residency and streaming

`router/adapter_service.py` acquires a lease for work coordinated by `router/residency.py`. The lease covers both model activation and generation, so a concurrent stream waits before swapping weights. The normal lifecycle is:

1. **Acquire.** Wait up to `FINAL_LEASE_TIMEOUT` (600 seconds by default). The server reports a busy condition if the wait expires.
2. **Activate.** Load weights lazily on first use, reuse the current runner for the same task, or detach the previous LoRA before attaching the next. General chat runs on the unadapted backbone.
3. **Run.** Stream model-selection details and task output over server-sent events. An invalid adapter attachment fails explicitly and clears the partially configured shared model so the next request can reload it.
4. **Release.** Release the lease after completion or cancellation. Loaded weights can remain resident for the next request.

| `FINAL_ADAPTER_POLICY` | Residency behavior |
|---|---|
| `swap` (default) | Switching between the shared backbone and the deepfake wrapper releases the previous backbone before loading the other. |
| `keep` | After first use, both can stay loaded. At most one task LoRA is attached to the shared backbone at a time. |

The single-worker launch configuration keeps residency state and the lease within one server process. `/adapters/status` reports the active task, loaded model state, and recent swaps. See [API](#api) for stream event types and [Adapters and paths](#adapters-and-paths) for local weight locations.

---

## Requirements

- Python 3.10+ (developed on 3.11)
- `fastapi`, `uvicorn`, `pydantic>=2`, `numpy`
- For real generation: `torch`, `transformers`, `peft`, `safetensors`, `pillow`, `torchvision`
- `laya` (the SDK that loads both Laya checkpoints). Without it the chat router cannot load: receipts say `gate-unavailable` and turns answer with the base model.
- Optional: `pytest` for the tests, `pyreadr` to split `.RData` TEP files

```powershell
pip install fastapi uvicorn numpy torch torchvision transformers peft safetensors pillow pytest
pip install laya   # or your internal wheel
```

## Adapters and paths

The weights live **inside this repository**: the base model in
`models/InternVL3-2B`, the task adapters in `adapters/`. They were copied from
the training runs, which keep their originals (`adapters/README.md` lists both
sides). Paths resolve from the repository root, so the service starts with no
environment variables; set any of them to point somewhere else.

| Variable | Default | Points to |
|---|---|---|
| `FINAL_BASE_DIR` | `models/InternVL3-2B` | pristine InternVL3-2B directory |
| `FINAL_ANOMALY_DIR` | `adapters/anomaly` | anomaly PEFT LoRA (`adapter_config.json` + `adapter_model.safetensors`) |
| `FINAL_REASONING_DIR` | `adapters/reasoning` | reasoning PEFT LoRA |
| `FINAL_DEEPFAKE_LLM_DIR` | `adapters/deepfake/llm_adapter` | deepfake LLM LoRA |
| `FINAL_DEEPFAKE_VISION_DIR` | `adapters/deepfake/vision_adapter` | deepfake vision LoRA |
| `FINAL_CUSTOM_HEADS` | `adapters/deepfake/custom_heads/custom_heads.safetensors` | deepfake classifier heads |

Other settings:

| Variable | Default | Meaning |
|---|---|---|
| `FINAL_ADAPTER_POLICY` | `swap` | `swap` or `keep` (see above) |
| `FINAL_LEASE_TIMEOUT` | `600` | seconds to wait for a busy model |
| `FINAL_LAYA_MIN_CONF` | `0.30` | Laya abstention threshold on max(p) |
| `FINAL_LAYA_ROUTER_DIR` | `models/laya_router` | fine-tuned BASE/DEEPFAKE Laya checkpoint (deepfake gate) |
| `FINAL_LAYA_ROUTER_DEVICE` | `cpu` | device for that checkpoint |
| `FINAL_STUB_GENERATION` | `0` | `1` = no weights; placeholder text, real routing and swap bookkeeping |
| `FINAL_TEP_TEST_DIR` | `data/tep_test` | TEP test runs for the anomaly tab |
| `FINAL_TEP_FAULT_ONSET` | `160` | sample index where faults start (both public test sets) |
| `FINAL_ANOMALY_REPO` | unset | path to the anomaly training repo, to use its trained LSTM-AE + CVA detector |
| `FINAL_ANOMALY_CONFIG` | `<repo>/configs/config.yaml` | config for that detector |
| `FINAL_ANOMALY_THRESHOLD` | `0.687363` | detector threshold shown in the UI |

## One-Command Launch (Recommended)

To launch the complete unified demonstration in a single command:

- **Windows Batch**: Double-click or run `run_demo.bat`
- **PowerShell**: Run `.\Start-Demo.ps1`

Both scripts automatically detect Python 3.12 (`torch 2.6.0+cu124`, `laya`, `peft`, `fastapi`), launch Uvicorn on `http://127.0.0.1:8000`, and open the demo interface in your default browser.

## Running Manually

```powershell
# real models (weights are in models/ and adapters/, no env vars needed)
python -m uvicorn api.server:app --host 0.0.0.0 --port 8000 --workers 1

# UI/demo without weights
$env:FINAL_STUB_GENERATION = "1"
python -m uvicorn api.server:app --port 8000
```

Open <http://localhost:8000>. The tabs are at `#chat`, `#anomaly` and
`#finance`. The pill in the top-right corner shows what is loaded right now.

Use `--workers 1`. Each worker process would load its own copy of the weights.

## Anomaly detection tab

1. **Dataset.** Put TEP test runs in `data/tep_test/`, or set `FINAL_TEP_TEST_DIR`. Supported formats:
   - Braatz `d01_te.dat … d21_te.dat` (`d00_te.dat` is used as the fault-free baseline)
   - per-run CSVs with 52 sensor columns, with the fault number in the file name (`fault4_run1.csv`)
   - `.npy` arrays shaped (T, 52)

   **This repo ships the Rieth et al. (2017) TEP testing set**, split into per-run CSVs
   under `data/tep_test/`: `fault0_run{1,2,3}.csv` (fault-free) plus
   `fault01..fault20_run{1,2,3}.csv`, 960 samples x 52 sensors each, ~22 MB in total.
   They were split from
   `../anomaly/data/raw/normal/TEP_FaultFree_Testing.csv` and
   `../anomaly/data/raw/faults/TEP_Faulty_Testing.csv`; the source export is
   untouched. `data/tep_test/dataset.json` records that provenance and the fault
   onset (sample 20 = 1 h in this export, not the 8 h of the Braatz files).
   To split more runs from the same sources:
   ```powershell
   python scripts/prepare_tep_testset.py --src TEP_FaultFree_Testing.csv TEP_Faulty_Testing.csv --out data/tep_test --runs 1 2 3
   ```
   The four **synthetic** runs stay in the picker as well (labelled `[SYNTHETIC]`):
   they are the *inject a fault* option, the dataset runs are the real ones. They are
   not TEP physics. Fault onset comes from `FINAL_TEP_FAULT_ONSET` if set, else
   `dataset.json`, else 160.
2. **Detection and diagnosis.** `POST /anomaly/run` replays the run through the trained stack in `anomaly/` (`FINAL_ANOMALY_REPO` points at another checkout):
   - **Layer A detector** — that repo's `TEPApp`: normal-only scaler, LSTM-AE + CVA, event aggregation and the v2 evidence bridge.
   - **L1 diagnosis** — the hybrid in `outputs/analysis/phase3a/hybrid/vocabfix/protocolA`: 323 page features → LightGBM (15 classes) → isotonic calibration → menu rule over the 15 faults plus `UNCLASSIFIED_OPEN_SET` (`docs/reports/HYBRID_LIVE_INTEGRATION_PLAN_2026-11-16.md` §9). CPU only, needs `lightgbm`. `TEPApp` stores the verdict as `report["diagnosis"]`; the timeline returns it per event and as the top-level `diagnosis`. It never edits the prose — the label is its own field (§9.5).
   The stored operating point (0.687) is kept because it alarms on only 2.0 % of the bundled fault-free windows; if a checkout's `threshold.json` fails that check, the threshold is re-derived at p99 and `detector.threshold_source` records it. The menu threshold stays `threshold.json`'s 1.0 (a pre-registered false-abstention budget, §9.9); `FINAL_ANOMALY_MENU_THRESHOLD` pins another value.
   **Measured on all 60 test runs** (single-event replays, fault onset 20): 31 named correctly, 23 abstained, 4 raised no event, 2 confidently wrong (Faults 3 and 9 answered `NORMAL_TRANSIENT`); the classifier's top-1 was right in 36/60. Fault-free runs come back `NORMAL_TRANSIENT`/`no_fault` or no event. This is well below the 0.996 the same artifacts score on benchmark pages — those pages carry `pre_anomaly_context.post_mean`/`delta` maps that a 20-sample pre-fault window cannot produce, and their events are built differently. The §9.8 497-item reproducibility gate could not be re-run here because the stored validation rows carry predictions, not evidence pages.
3. **Evidence.** A confirmed event becomes the structured evidence dictionary described in the integration guide (§2.2): the top deviating sensors with observed and baseline values, deviation %, z-score and trend; the onset sequence; the candidate subsystem; safety limits; and severity.
4. **Reasoning.** `POST /anomaly/reason` sends the evidence through **Laya**. The sensor-vector modality routes it to `anomaly`, the anomaly LoRA is loaded if needed, and the adapter streams a JSON root-cause report using the training-time framing (`[ANOMALY INCIDENT TELEMETRY]` block). Follow-up questions use the follow-up system prompt with the same telemetry. The model only ever sees the evidence, never the raw time series.
5. **Comparison.** Tick "Show dataset fault label" to compare the diagnosis with the run's IDV label.

## Finance portfolio tab

The Finance workspace provides an interactive paper-trading and portfolio management environment evaluated over **49 Nifty equities**, powered by the **state-aware InternVL3-2B + LoRA RL adapter** (`adapters/internvl3_state_rl` or `adapters/finance_policy`).

### Three Distinct Simulation Modes

1. **Mode 1: Final Benchmark Replay (Jan 2025 – Jan 2026)**
   - Replays 270 historical trading sessions from the primary test set.
   - Demonstrates +14.53% cumulative return net of fees, outperforming buy-and-hold and untrained references.
   - Stepping: `▶ Start simulation`, `Next day`, or `Next rebalance` (every 5 trading days).

2. **Mode 2: 2026 YTD History Replay (Jan 1, 2026 – Yesterday)**
   - Continuous daily trading replay spanning the entire 2026 year-to-date history (216+ trading sessions).
   - Simulates realistic daily rebalancing and state accumulation up to the most recent historical close.

3. **Mode 3: Live Real-Time Market Trading (Today's Live Session)**
   - Resumes seamlessly from yesterday's closing portfolio state.
   - **`🔄 Fetch Live Quotes`**: Queries Yahoo Finance real-time intraday quotes for all 49 Nifty components (falls back gracefully to offline synthetic delta cache if offline).
   - **`🤖 Run Model Decision`**: Invokes the InternVL3-2B RL specialist with current holdings and live market technicals to produce optimal portfolio target weights.
   - **`📌 Settle & Close Today`**: Commits the live trading day, records realized P&L and fees, and writes directly to permanent JSON storage (`data/finance_paper/live_portfolio_store.json` + automatic backup).
   - **`⚡ Step Live Day`**: Executes combined fetch, decision, execution, and step in a single operation.

### JSON Storage Architecture

The live portfolio state is persisted across server restarts in:
- `data/finance_paper/live_portfolio_store.json`
- `data/finance_paper/live_portfolio_store.backup.json`

The JSON store tracks cash balance, equity, cumulative fees, per-holding share counts, market values, and a full chronological history of daily settlement records.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | web UI |
| POST | `/chat/stream` | end-user chat (SSE) |
| GET | `/chat/history/{conversation_id}` | saved transcript and upload metadata |
| GET | `/chat/history/{conversation_id}/images/{image_id}` | original uploaded image |
| POST | `/route/laya/predict` | research endpoint with full routing and generation receipts (SSE) |
| GET | `/adapters/status` | what is loaded, the policy, and recent swaps |
| POST | `/adapters/release` | unload everything |
| GET | `/anomaly/scenarios` | available TEP runs |
| POST | `/anomaly/run` | `{scenario_id}` → detection timeline + events (JSON) |
| POST | `/anomaly/reason` | `{evidence, values?, question?, history?}` → RCA report or follow-up answer (SSE) |
| POST | `/finance/paper/sessions` | Create or load simulation session (`mode`: `benchmark`, `ytd`, or `live`) |
| GET | `/finance/paper/sessions/{id}` | Retrieve current portfolio status, holdings, and metrics |
| POST | `/finance/paper/sessions/{id}/advance` | Advance session (`mode`: `day` or `rebalance`) |
| POST | `/finance/paper/sessions/{id}/reset` | Reset simulation account with fresh capital |
| POST | `/finance/paper/live/refresh` | Mode 3: fetch latest live market quotes |
| POST | `/finance/paper/live/decide` | Mode 3: run InternVL3-2B model decision & rebalance |
| POST | `/finance/paper/live/settle` | Mode 3: settle & commit day to `live_portfolio_store.json` |
| GET | `/route/stats`, `/health` | counters and health |

SSE events (one JSON object per `data:` line):

```
routing      {"router", "task", "reason", "input": <five-field state>, "output": <gate route/probabilities>, "input_tokens", "input_budget"}
route        {"task": "reasoning", "label": ...}           Laya's choice
context      {"history_turns", "analysis_id", "image_id", "analysis_supplied"}   what generation received
adapter      {"task", "loaded": [...], "unloaded": [...], "cold", "swap_ms"}
verdict      {"verdict": "REAL|FAKE", "confidence", "hotspots", "spectral"}   deepfake
analysis_saved {"analysis_id", "image_id", "verdict", "confidence"}          deepfake
thinking     {"text"}   deliberation (the UI shows it collapsed)
token        {"text"}   visible answer, streamed as it is generated
notice       {"text"}   UI feedback (unreadable image, busy, load failure); not part of the conversation
done         {"conversation_id"}
```

## Tests

```powershell
python -m pytest -q tests
```

The comprehensive test suite (75 passed tests) covers:
- `tests/test_three_simulation_modes.py`: Mode 1 (Benchmark Replay), Mode 2 (2026 YTD History Replay), and Mode 3 (Live Real-Time Market with refresh, decide, and JSON settlement).
- `tests/test_internvl3_state_rl_simulation.py`: State-aware RL policy evaluation and paper account stateful execution.
- `tests/test_live_market_simulation.py`: Live market sessions and daily progression.
- `tests/test_residency.py`: Lazy loading, one LoRA at a time, backbone swaps, recovery from a failed attach, cross-thread lock release.
- `tests/test_api_stub.py`: Chat task changes swap adapters, text-only deepfake does not evict loaded adapter, anomaly tab end to end, disconnect cleanup.
- `tests/test_anomaly_classification.py`: TEP anomaly classification and diagnosis hybrid.
- `tests/test_multiface_pipeline.py`: YOLO face detection and bounding box pipeline.
- `tests/test_router_cases.py`: LAYA router decision rules and residency interactions.

Live-model regression scripts are in `scripts/`. For example,
`scripts/verify_chat_routing.py` and `scripts/verify_deepfake_live.py` load the
real weights, so stop the server before running them.

`scripts/verify_trained_routing.py` checks the five routing cases against the
fine-tuned checkpoint (no generation), and
`scripts/live_chat_trace.py` posts one turn to a running server and prints the
routing/context/adapter receipts.

## Repository layout

```
run_demo.bat             One-command Windows launcher for the unified demo
Start-Demo.ps1           PowerShell launcher for the unified demo
api/server.py            FastAPI app, SSE endpoints, lease handling
api/finance.py           Finance endpoints (overview, benchmark, quotes)
api/paper.py             Finance Paper Trading endpoints (3 modes, live settle)
finance/                 Finance RL engine, state policy, live market service
finance/live_manager.py  3 simulation modes manager & JSON portfolio persistence
finance/paper_engine.py  Historical benchmark simulator & multi-asset accounting
router/trained_router.py fine-tuned BASE/DEEPFAKE chat router (five-field state)
router/conversations.py  server-side turns, image assets, saved analyses
router/laya_router.py    four-way Laya router (anomaly + research endpoints)
router/residency.py      lazy load / swap policy (torch-free, unit-tested)
router/adapter_service.py  real backends (PEFT attach/unload, deepfake wrapper), streaming + image answers
router/prompts.py        training-faithful system prompts per task
deepfake/                ported DeepfakeReasoningModel wrapper, loader, forensics
tep_sim/                 TEP metadata, dataset loading, detector, evidence → prompt
models/InternVL3-2B/     pristine shared base weights (local copy, git-ignored)
adapters/                task LoRAs + deepfake heads (local copies, git-ignored)
ui/index.html            single-page UI (Chat · Anomaly detection · Finance)
ui/finance.js            Finance workspace controller (3 modes + live controls)
ui/finance.css           Finance workspace styling
data/finance_paper/      Live portfolio store JSON, backups & market cache
scripts/                 live-model probes and dataset preparation
guides/                  integration guide and research report drafts
tests/                   pytest suite (75 regression & integration tests)
```

## Troubleshooting

- **"I couldn't load the … adapter"**: a path is wrong or the weights don't match the base. The server log has the full traceback. LoRA attach fails loudly when keys don't map ("Refusing silent base-model generation"). The service then drops the half-wrapped base, and the next request loads a clean one.
- **CUDA out of memory when switching to deepfake**: use the default `swap` policy, which keeps only one backbone resident.
- **Every chat turn routes to `general`**: the fine-tuned checkpoint is missing (`FINAL_LAYA_ROUTER_DIR`/`models/laya_router`) and receipts say `gate-unavailable`. Check the `routing` event's `reason`.
- **"The model is busy"**: another stream holds the lease. It is released when that stream finishes or its client disconnects.
