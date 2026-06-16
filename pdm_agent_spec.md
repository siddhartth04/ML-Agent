# Predictive Maintenance Agent — Engineering Specification

> **Purpose of this document.** This is a build specification for an AI/ML engineering agent
> that performs predictive maintenance (PdM) inside an industrial platform. It is written to be
> handed to Claude Code (or a similar coding agent) as the source of truth for what to build.
> It defines scope, architecture, module interfaces, hard constraints, and build order.
>
> **Read the "Non-negotiable constraints" section first.** Several intuitive-sounding goals are
> physically impossible in PdM, and the value of this system depends on respecting those limits
> rather than building an impressive-looking demo that fails on real data.

---

## 1. What we are building

An **on-demand predictive maintenance agent** that lives inside an industrial platform where
sensor data continuously accumulates. Its responsibilities:

- **Ingest data from any source and any format** — SCADA exports, raw sensor streams, CSV, JSON,
  a live database connection. Source and format are handled only at the front door; everything
  downstream sees one normalized internal representation.
- **Handle many machines, each with different sensors/features.** Each machine is modeled
  individually. "Different features per machine" is expected and handled per machine, not forced
  into a single universal model.
- **Run on demand.** When a user clicks "predict maintenance," the agent returns a prediction
  using all data available up to that instant. A later click naturally uses more data (old + new)
  because more has accumulated. This is achieved by **inference on the latest data**, not by
  retraining on every click.
- **Retrain deliberately in the background**, on a **per-machine cadence**, each retrain using the
  full accumulated history. Retraining is never triggered by a user click.
- **Produce the best maintenance insight the data can support** — failure prediction when failure
  history exists, anomaly detection when it does not (see constraints).
- Be **LLM-agnostic**: all LLM reasoning goes through **LiteLLM** so any provider/model can be
  swapped in via config.

### What this is NOT
- It is **not** a single universal model that predicts any machine with high accuracy.
- It is **not** a system that can predict failures from data containing no failure history.
- It is **not** an autonomous replacement for an engineer. It amplifies one, with a human in the
  loop at defined checkpoints.

---

## 2. Non-negotiable constraints (read before building)

These are physical/statistical limits, not preferences. Build the system so it respects them by
construction. Do **not** "work around" them.

1. **No failure prediction without failure history.** A model can only learn a failure pattern if
   the training data contains examples of failures. For a machine with no recorded failures, the
   correct output is **anomaly detection** (deviation from learned "normal"), explicitly labeled as
   such — never a failure prediction dressed up as one.

2. **Accuracy is the wrong primary metric.** Failures are rare; a model predicting "no failure"
   forever can be 98% accurate and useless. Primary metrics are **recall on the failure class,
   precision, and lead time**. Optimize for recall at an acceptable precision floor, weighted by the
   asymmetric cost of a missed failure vs. a false alarm.

3. **Every prediction must carry uncertainty + data-quality + provenance.** No naked point
   estimates. A prediction is a structured object (see §5), never a bare number.

4. **The agent must be able to abstain.** "Insufficient data to be confident" is a valid, expected
   output. An agent that always answers is less trustworthy than one that knows when not to.

5. **No data leakage. Point-in-time correctness is mandatory.** Every feature at any timestamp must
   be computable using only data that was actually available at that timestamp, accounting for
   ingestion lag. Time-based splits only — never random k-fold on time series.

6. **One shared feature layer for training and inference.** Features must be computed by the same
   code path in training (batch) and serving (live), to prevent training/serving skew.

7. **A gap in the data stream is ambiguous and must never be silently imputed.** Distinguish sensor/
   connection dropout from a machine going quiet (which is itself a signal). Missing/stale data
   lowers the prediction's confidence; it does not get filled in as if nothing happened.

8. **Retraining is deliberate, validated, and reviewed — never automatic on a click**, and never an
   unreviewed swap of the live model.

9. **Generality is earned, not hardcoded.** Build for one asset class first, behind a plugin
   interface that lets additional asset classes be added as config/plugins without a rewrite.

If a requested feature conflicts with one of these, surface the conflict instead of silently
building the impossible version.

---

## 3. High-level architecture

```
                         ┌─────────────────────────────────────────────┐
   any source/format ──► │ 1. INGESTION LAYER                           │
   (CSV/JSON/SCADA/DB)    │    format readers → normalized internal repr │
                         └───────────────────────┬─────────────────────┘
                                                 │ canonical time-series records
                         ┌───────────────────────▼─────────────────────┐
                         │ 2. PROFILING + SEMANTIC MAPPING               │
                         │    detect sampling rate, missingness,         │
                         │    map raw tags → semantic roles              │
                         │    detect label availability                  │
                         └───────────────────────┬─────────────────────┘
                                                 │ profiled, role-tagged data
                         ┌───────────────────────▼─────────────────────┐
                         │ 3. PROBLEM-FRAMING ROUTER  (the "brain")      │
                         │    → anomaly detection | classification | RUL │
                         └───────────────────────┬─────────────────────┘
                                                 │ framing decision
                         ┌───────────────────────▼─────────────────────┐
                         │ 4. FEATURE LAYER  (point-in-time correct)     │
                         │    role-based templates, shared train/serve   │
                         └───────────────────────┬─────────────────────┘
                                                 │ feature frames
              ┌──────────────────────────────────┼──────────────────────────────────┐
              ▼                                                                       ▼
   ┌──────────────────────┐                                          ┌──────────────────────┐
   │ 5a. TRAINING PATH     │   (background, per-machine cadence)      │ 5b. INFERENCE PATH    │
   │ full history → model  │                                          │ latest window → pred. │
   │ + validation + leakage│                                          │ fast, fixed model     │
   │ checks                │                                          │ (this is the "click") │
   └──────────┬───────────┘                                          └──────────┬───────────┘
              │ validated model (registry)                                       │ prediction object
              ▼                                                                   ▼
   ┌──────────────────────────────────────────────────────────────────────────────────────┐
   │ 6. AGENT ORCHESTRATION LAYER (LiteLLM-backed)                                           │
   │    routes data, matches tags→roles, narrates decisions, turns model output into        │
   │    human-readable maintenance recommendations, manages per-machine pipelines           │
   └──────────────────────────────────────────────────────────────────────────────────────┘
              │
              ▼
   ┌──────────────────────────────────────────────────────────────────────────────────────┐
   │ 7. HUMAN-IN-THE-LOOP CHECKPOINTS                                                        │
   │    confirm framing · sanity-check labels · sign off before output → maintenance action │
   └──────────────────────────────────────────────────────────────────────────────────────┘
```

**Separation of intelligence:** the LLM (via LiteLLM) handles fuzzy reasoning — tag-to-role
matching, framing narration, recommendation phrasing, config generation. The **modeling stays
classical ML/statistics** (gradient boosting, anomaly detectors, survival/RUL models). This division
is deliberate, not a limitation.

---

## 4. Module specifications

### 4.1 Ingestion layer
- One **reader per format** (`CsvReader`, `JsonReader`, `DbReader`, extensible). Each reader's only
  job: parse its format into the **canonical internal record** (see below). Adding a format = adding
  one reader; nothing downstream changes.
- **Canonical internal record** (the single representation everything downstream uses):
  `(machine_id, timestamp, sensor_tag, value, unit?, source_meta)` — a long/tidy time-series form.
- Readers must preserve original timestamps and record ingestion time where available (needed for
  point-in-time correctness).

### 4.2 Profiling + semantic mapping
- **Profiling (no LLM):** per sensor, detect sampling rate, value ranges, missingness pattern,
  whether values are raw high-frequency waveforms or pre-aggregated trends, and timestamp regularity.
- **Semantic mapping (LLM-assisted via LiteLLM):** map each raw `sensor_tag` to a **canonical role**
  from a controlled vocabulary, e.g. `vibration`, `temperature`, `pressure`, `current`, `speed`,
  `flow`, `acoustic`, `oil_temp`, `dissolved_gas`, … Use tag name + unit + value statistics as
  features for the match; the LLM resolves ambiguous cases. **A human confirms the mapping**
  (checkpoint). Unmapped tags are carried through but flagged.
- **Label-availability detection:** determine, per machine, whether the data contains any failure/
  repair/maintenance events. This drives the framing router. Sources of labels: explicit failure
  flags, maintenance/work-order logs, downtime records, or derivable run-to-failure cycles.

### 4.3 Problem-framing router (the brain)
Pure decision logic; fully specifiable without data. Per machine:

```
has_failure_labels?
├── no  → ANOMALY DETECTION
│         (learn "normal", flag deviations; output is anomaly score + context,
│          explicitly NOT a failure prediction)
└── yes → has run-to-failure sequences (full degradation cycles)?
          ├── no  → CLASSIFICATION  ("will fail within horizon N?")
          │          handle heavy class imbalance; optimize recall@precision-floor
          └── yes → RUL REGRESSION  (remaining useful life)
                     also consider SURVIVAL ANALYSIS (time-to-event w/ censoring)
```
The router records *why* it chose a framing (for provenance) and routes to a human for confirmation.

### 4.4 Feature layer (point-in-time correct, shared)
- **Two sub-layers:**
  1. **Semantic → feature templates.** Features are defined **per role**, not per raw tag. Example:
     any `vibration` role → spectral kurtosis, envelope RMS, band energies over the trailing window;
     any `temperature` role → rolling mean/slope/trend; etc. A machine missing a role simply has that
     feature **explicitly absent** (not zero-filled).
  2. **Point-in-time computation.** Use as-of joins; account for ingestion lag. A feature timestamped
     `t` may only use data that had arrived by `t`.
- **Single code path** used by both training (batch over history) and inference (latest window). This
  is mandatory to avoid training/serving skew.
- **Trailing window, not single reading.** Inference fetches a window of recent history sufficient to
  compute every feature (e.g. if a feature is a 1-hour rolling stat, fetch ≥1 hour). PdM is about
  trend/trajectory, not instantaneous value.

### 4.5 Model layer
Model choice follows the framing (mechanical once framing + features are set):

| Framing | Default model | Notes |
|---|---|---|
| Anomaly detection, low-dim | Isolation Forest / PCA reconstruction error | needs only "normal" data |
| Anomaly detection, high-dim/sequential | Autoencoder / LSTM-autoencoder | reconstruction error as score |
| Classification (tabular features) | **LightGBM / XGBoost** (default) | handles missing features natively, interpretable; dominates real-world PdM |
| RUL regression (engineered features) | Gradient boosting | strong baseline; often beats deep nets on limited data |
| RUL regression (raw sequences, ample data) | Temporal CNN / Transformer (PyTorch) | only when data volume justifies |
| Time-to-event with censoring | Cox PH / Weibull AFT (`lifelines`) | often the statistically correct framing; don't skip |

- **Gradient-boosted trees are the default** for labeled tabular PdM precisely because they tolerate
  missing features — essential when machines have different sensor sets.
- **Uncertainty quantification is required** on every model: prediction intervals (e.g. conformal
  prediction via MAPIE) or model-native uncertainty. No naked point estimates.

### 4.6 Validation harness (research-grade now, ops-grade later)
- **Time-based splits only.** No random shuffling of time series.
- **Automated leakage check** before any metric is trusted: verify temporal ordering; verify no
  feature uses post-timestamp data; flag suspiciously good metrics as likely leakage.
- **Metrics:** recall (failure class), precision, lead time distribution, false-alarm rate. Accuracy
  may be reported but is never the optimization target.
- **Reproducibility:** seeded runs, versioned configs, deterministic pipelines.
- **Prove on public benchmarks first:** wire the full pipeline against **NASA C-MAPSS** (RUL) and
  **CWRU bearing dataset** (fault classification) before touching real plant data. Replay the
  benchmark **row-by-row in timestamp order** through the same as-of feature layer the live DB will
  use, to validate streaming/point-in-time logic offline. When the real DB arrives, swap the replay
  source for the live connection — nothing else changes.

### 4.7 Inference path (the "click")
- Triggered on demand. Steps: fetch latest trailing window for the machine from the data source →
  run through the shared feature layer → run the **frozen** validated model → attach uncertainty +
  data-quality note + provenance → return prediction object.
- Must return in **seconds**. It is pure inference; it never trains.
- New data is incorporated **as inference input** (the window reads the newest data), not by
  relearning. This is how "later click uses old + new data" is satisfied cheaply.

### 4.8 Background retraining
- **Per-machine cadence** (e.g. baseline every 1–3 months; do NOT hardcode a single global timer —
  store cadence as a per-machine setting). Calibrate actual periods per machine once data reveals
  each machine's drift rate and failure frequency.
- **Triggers:** scheduled cadence (floor) **OR** drift detected **OR** a meaningful batch of new
  failures accumulated — whichever fires first.
- **Each retrain uses the full accumulated history** (old + new), not a short recent slice. The
  cadence is how *often* you retrain; the training window is *all usable history*.
- **Caution:** retraining on a period containing no failures can teach the model that failures don't
  occur. Guard against diluting the failure signal; retraining is most valuable when new failure
  examples have arrived.
- New model is **validated, then reviewed, then swapped** into the registry. Never an automatic
  unreviewed swap.

### 4.9 Agent orchestration (LiteLLM)
- All LLM calls go through **LiteLLM** so any provider/model is configurable (provider, model name,
  keys, params in config — no hardcoded provider).
- LLM responsibilities (reasoning, not modeling): tag→role mapping for ambiguous tags; explaining the
  chosen framing; converting model output (anomaly score / probability / RUL + SHAP) into a plain-
  language maintenance recommendation for a technician; generating/validating per-machine pipeline
  config.
- Orchestration responsibilities (code, not LLM): manage per-machine pipelines, schedule inference,
  collect outputs, flag concerning machines, route to human checkpoints.

### 4.10 Human-in-the-loop checkpoints
At minimum: (a) confirm semantic tag→role mapping, (b) confirm problem framing per machine,
(c) sanity-check labels, (d) sign off before any prediction becomes a maintenance action. Design
these in from the start; they are cheap now and painful to retrofit.

---

## 5. The output contract (define/implement first)

Every prediction the system emits is a structured object, never a bare number:

```json
{
  "machine_id": "string",
  "timestamp": "ISO-8601 (instant the prediction was made)",
  "framing": "anomaly_detection | classification | rul_regression | survival",
  "prediction": {
    "type": "failure_probability | rul_estimate | anomaly_score",
    "value": "number",
    "interval": { "low": "number", "high": "number", "confidence": 0.8 },
    "horizon": "e.g. '14 days' (for classification/RUL)"
  },
  "uncertainty": {
    "confidence": "number 0-1",
    "basis": "e.g. 'matches 6 of 9 historical degradation cases'"
  },
  "data_quality": {
    "window_coverage": "fraction of expected data present in the window",
    "stale": "bool",
    "gaps_detected": "bool",
    "gap_interpretation": "sensor_dropout | machine_offline | unknown"
  },
  "provenance": {
    "model_id": "string",
    "model_version": "string",
    "features_used": ["..."],
    "history_span_backing_model": "e.g. '14 months'",
    "trained_at": "ISO-8601"
  },
  "abstained": "bool",
  "abstain_reason": "string | null",
  "recommendation": "human-readable text (LLM-generated, reviewed)"
}
```

Build this contract **first**. Every downstream component must produce/respect it.

---

## 6. Build order (do not skip ahead)

1. **Output contract** (§5) — written and implemented as the shared type first.
2. **Problem-framing router** (§4.3) — pure logic, no data needed.
3. **Ingestion layer + canonical record** (§4.1) — CSV + JSON + DB readers.
4. **Profiling + semantic mapping** (§4.2) — including label-availability detection.
5. **Shared, point-in-time feature layer** (§4.4) — one code path, role-based templates.
6. **Validation harness + leakage checks** (§4.6) — wired against C-MAPSS and CWRU.
7. **Model layer** (§4.5) for ONE asset class first (rotating equipment: motors/pumps/fans), behind
   a plugin interface.
8. **Inference path** (§4.7) — replayed stream first, real DB later (same code).
9. **Background retraining** (§4.8) — per-machine cadence + triggers.
10. **Agent orchestration via LiteLLM** (§4.9) + **human checkpoints** (§4.10).

Generalize to additional asset classes (electrical, hydraulic, …) only after one class works
end-to-end with defensible numbers.

---

## 7. Suggested tech stack

- **Language:** Python.
- **LLM abstraction:** **LiteLLM** (provider-agnostic; configure model/provider/keys in config).
- **Tabular models:** LightGBM / XGBoost. **Deep sequence models:** PyTorch.
- **Survival analysis:** lifelines. **Signal features:** scipy.signal, librosa.
- **Uncertainty:** MAPIE (conformal prediction). **Explainability:** SHAP.
- **Validation:** scikit-learn time-series splitters; custom leakage checks.
- **Benchmark datasets:** NASA C-MAPSS (RUL), CWRU bearing (fault classification).
- Mature/boring libraries are correct here. Precision comes from using them correctly, not from
  collecting exotic ones.

---

## 8. Calibrate-later items (design the mechanism now, set numbers with real data)

- Exact per-machine retraining cadence (driven by each machine's drift rate + failure frequency).
- Inference cadence / trailing-window size per asset (driven by how fast each failure mode develops).
- Drift-detection thresholds that trigger early retraining.
- Whether the DB stores raw high-frequency waveforms (→ heavy signal processing in the feature layer)
  or pre-aggregated trends (→ lighter trend computation). This affects latency/storage design.

Architect so each of these is a configurable per-machine setting, not a hardcoded global constant.
