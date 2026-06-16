# Predictive Maintenance Agent — Engineering Specification (v2, merged)

> **Purpose of this document.** This is a build specification for an AI/ML engineering agent
> that performs predictive maintenance (PdM) inside the Kinesis industrial platform. It is written
> to be handed to Claude Code (or a similar coding agent) as the source of truth for what to build.
> It defines scope, architecture, module interfaces, hard constraints, and build order.
>
> **Read the "Non-negotiable constraints" section first.** Several intuitive-sounding goals are
> physically impossible in PdM, and the value of this system depends on respecting those limits
> rather than building an impressive-looking demo that fails on real data.
>
> **About this v2.** This merges the original single-customer engineering spec with the cross-customer
> *product* layer that makes Kinesis work for "any manufacturer," not just one steel plant. Three
> things were added — an **equipment-class ontology**, **physics-first features**, and a **label-
> graduation loop** wired to Kinesis. Added/changed material is tagged **`[v2]`** so you can see
> exactly what is new. The original's rigor (output contract, abstain, point-in-time correctness,
> benchmark-first validation, inference/retrain split) is preserved unchanged — it is the skeleton;
> the v2 additions are the organs it was missing.

---

## 0. Product framing `[v2]`

Version 1 targets a **steel plant**. The long-term goal is that **any manufacturer can onboard and
get predictive maintenance** with minimal bespoke work. That goal does **not** mean one universal
model. It means:

- **A few hand-authored *templates* (one per equipment class), which auto-stamp out many trained
  *model instances* (per asset).** Your engineering effort scales with the number of *equipment
  classes in the world* (small, slow-growing) — not the number of machines (huge) or customers
  (your growth metric).
- **An abstraction layer** — an equipment-class ontology + a canonical feature schema — that lets a
  steel plant and a cement plant be described in one vocabulary, so onboarding customer #10 is
  cheaper than customer #1.
- **A label-acquisition loop**: every completed work order in Kinesis becomes a training label, and
  each asset *graduates* from anomaly → classification → RUL as labels accumulate.

**Hold this tension deliberately (see constraint 9):** build the *mechanism* for generality now
(ontology, plugin interface, canonical feature schema), but **prove one asset class end-to-end on
real data before populating a second.** Design the cookie-cutter slot; cut one flavor of cookie
first.

---

## 1. What we are building

An **on-demand predictive maintenance agent** that lives inside the Kinesis platform where sensor
data continuously accumulates. Its responsibilities:

- **Ingest data from any source and any format** — SCADA exports, raw sensor streams, CSV, JSON,
  a live database connection, **or Kinesis Kafka topics `[v2]`**. Source and format are handled only
  at the front door; everything downstream sees one normalized internal representation.
- **Handle many machines, each with different sensors/features.** Each machine is modeled
  individually. "Different features per machine" is expected and handled per machine, not forced
  into a single universal model.
- **Map every machine to a standard equipment class `[v2]`** so that templates, features, and (for
  supervised framings) pooled cross-asset learning apply automatically.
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
   **`[v2]` clarification:** "earned, not hardcoded" governs *populating* the ontology with asset
   classes, **not** building the ontology mechanism. Build the ontology, plugin interface, and
   canonical feature schema up front (they are cheap and painful to retrofit); populate exactly one
   class until it works end-to-end with defensible numbers.

10. **Physics before learning, where physics exists `[v2]`.** For asset classes with known failure
    physics (e.g. rotating equipment bearing fault frequencies), compute the physics-derived
    features deterministically and prefer them. They need zero training data, are explainable, and
    transfer across customers unchanged. ML augments physics; it does not replace it where physics is
    available.

11. **Labels are a product input, not a given `[v2]`.** The system must *acquire* labels over time
    from the Kinesis work-order/outcome loop (§4.11), not assume a labeled dataset exists. Cold-start
    is the default state of every new customer and must be a first-class, designed-for condition.

If a requested feature conflicts with one of these, surface the conflict instead of silently
building the impossible version.

---

## 3. High-level architecture

```
                         ┌─────────────────────────────────────────────┐
   any source/format ──► │ 1. INGESTION LAYER                           │
   (CSV/JSON/SCADA/DB/   │    format readers → normalized internal repr │
    Kafka [v2])          └───────────────────────┬─────────────────────┘
                                                 │ canonical time-series records
                         ┌───────────────────────▼─────────────────────┐
                         │ 2. PROFILING + SEMANTIC MAPPING               │
                         │    detect sampling rate, missingness,         │
                         │    map raw tags → semantic roles              │
                         │    map asset → equipment class (ontology)[v2] │
                         │    detect label availability                  │
                         └───────────────────────┬─────────────────────┘
                                                 │ profiled, role-tagged, class-tagged data
                         ┌───────────────────────▼─────────────────────┐
                         │ 3. PROBLEM-FRAMING ROUTER  (the "brain")      │
                         │    → anomaly detection | classification | RUL │
                         └───────────────────────┬─────────────────────┘
                                                 │ framing decision
                         ┌───────────────────────▼─────────────────────┐
                         │ 4. FEATURE LAYER  (point-in-time correct)     │
                         │    role-based templates + physics features[v2]│
                         │    shared train/serve                         │
                         └───────────────────────┬─────────────────────┘
                                                 │ feature frames
              ┌──────────────────────────────────┼──────────────────────────────────┐
              ▼                                                                       ▼
   ┌──────────────────────┐                                          ┌──────────────────────┐
   │ 5a. TRAINING PATH     │   (background, per-machine cadence)      │ 5b. INFERENCE PATH    │
   │ full history → model  │   anomaly: per-asset                     │ latest window → pred. │
   │ + validation + leakage│   supervised: per-CLASS, pooled [v2]     │ fast, fixed model     │
   │ checks                │                                          │ (this is the "click") │
   └──────────┬───────────┘                                          └──────────┬───────────┘
              │ validated model (registry)                                       │ prediction object
              ▼                                                                   ▼
   ┌──────────────────────────────────────────────────────────────────────────────────────┐
   │ 6. AGENT ORCHESTRATION LAYER (LiteLLM-backed)                                           │
   │    routes data, matches tags→roles, maps assets→classes, narrates decisions, turns     │
   │    model output into human-readable maintenance recommendations (RAG-enriched [v2]),    │
   │    manages per-machine pipelines                                                        │
   └──────────────────────────────────────────────────────────────────────────────────────┘
              │
              ▼
   ┌──────────────────────────────────────────────────────────────────────────────────────┐
   │ 7. HUMAN-IN-THE-LOOP CHECKPOINTS                                                        │
   │    confirm tag→role · confirm asset→class [v2] · confirm framing · sanity-check labels  │
   │    · sign off before output → maintenance action                                        │
   └──────────────────────────────────────────────────────────────────────────────────────┘
              │
              ▼  outcomes (work-order completions) [v2]
   ┌──────────────────────────────────────────────────────────────────────────────────────┐
   │ 8. LABEL-GRADUATION LOOP (Kinesis execution.outcomes) [v2]                              │
   │    completed work orders → labels → assets graduate anomaly → classification → RUL      │
   └──────────────────────────────────────────────────────────────────────────────────────┘
```

**Separation of intelligence:** the LLM (via LiteLLM) handles fuzzy reasoning — tag-to-role
matching, **asset-to-class mapping `[v2]`**, framing narration, recommendation phrasing, config
generation. The **modeling stays classical ML/statistics** (gradient boosting, anomaly detectors,
survival/RUL models). This division is deliberate, not a limitation.

**Detect → explain → act `[v2]`:** small classical models *detect*; the LLM + knowledge graph
*explain and recommend*; the Kinesis orchestrator/agents *act* (draft work orders, pull manuals,
suggest parts). Do not blur these layers.

---

## 3a. Equipment-class ontology `[v2]`

This is the layer that makes Kinesis a product rather than a bespoke deployment. It sits **above** the
sensor-role vocabulary of §4.2.

- **Standard taxonomy.** Adopt **ISO 14224** (reliability & maintenance data taxonomy) for equipment
  classes and **ISO 13374** (condition-monitoring architecture) for the processing stages. Do not
  invent a taxonomy from scratch.
- **Three nested levels:**
  - **Equipment class** — e.g. `rotating_machine`, `electric_motor`, `pump`, `gearbox`, `fan`,
    `conveyor`, `furnace`, `hydraulic_system`.
  - **Component type** — e.g. `bearing`, `gear`, `seal`, `belt`, `impeller`, `winding`.
  - **Failure mode** — attached to component types, e.g. `bearing_outer_race`, `bearing_inner_race`,
    `gear_tooth_wear`, `seal_leak`, `winding_insulation`.
- **What the ontology drives:**
  1. **Template selection** — class → feature template + default model + validation protocol.
  2. **Physics parameters** — class/component → which physics features apply and what asset
     parameters they need (e.g. bearing geometry, shaft RPM source tag).
  3. **Cross-asset pooling** — supervised models pool labels across assets *of the same class*
     (§4.5, §5a).
  4. **Failure-mode vocabulary** — gives the explanation layer (§4.9) a controlled set of causes to
     map anomalies onto.
- **Per-customer mapping is config, not code.** Onboarding maps a customer's assets to classes
  (LLM-assisted, human-confirmed — §4.2). A class never seen before is the *only* trigger to author a
  new template; once authored, every future customer with that class benefits.
- **Data model (illustrative):**
  `asset(asset_id, customer_id, equipment_class, components[], physics_params{}, criticality, line)`
  where `physics_params` carries e.g. `{bearing: {n_balls, ball_dia, pitch_dia, contact_angle},
  rpm_source_tag}`.

**Build note:** ship the ontology with **one** fully-populated class for V1 (rotating equipment —
motors/pumps/fans), plus the empty slots and plugin interface for the rest.

---

## 4. Module specifications

### 4.1 Ingestion layer
- One **reader per format** (`CsvReader`, `JsonReader`, `DbReader`, **`KafkaReader` `[v2]`**,
  extensible). Each reader's only job: parse its format into the **canonical internal record** (see
  below). Adding a format = adding one reader; nothing downstream changes.
- **Canonical internal record** (the single representation everything downstream uses):
  `(machine_id, timestamp, sensor_tag, value, unit?, source_meta)` — a long/tidy time-series form.
- Readers must preserve original timestamps and record ingestion time where available (needed for
  point-in-time correctness).
- **`[v2]` Kinesis source.** `KafkaReader` consumes `telemetry.normalized` (and replays
  `execution.outcomes` for labels — §4.11) so the agent runs natively inside Kinesis. Offline/file
  readers remain for benchmarking and for customers who export rather than stream.

### 4.2 Profiling + semantic mapping
- **Profiling (no LLM):** per sensor, detect sampling rate, value ranges, missingness pattern,
  whether values are raw high-frequency waveforms or pre-aggregated trends, and timestamp regularity.
- **Semantic mapping (LLM-assisted via LiteLLM):** map each raw `sensor_tag` to a **canonical role**
  from a controlled vocabulary, e.g. `vibration`, `temperature`, `pressure`, `current`, `speed`,
  `flow`, `acoustic`, `oil_temp`, `dissolved_gas`, … Use tag name + unit + value statistics as
  features for the match; the LLM resolves ambiguous cases. **A human confirms the mapping**
  (checkpoint). Unmapped tags are carried through but flagged.
- **Asset → equipment-class mapping (LLM-assisted) `[v2]`:** in the same onboarding pass, map each
  machine to an **equipment class** from the ontology (§3a) using asset name/description, its mapped
  sensor roles, and any nameplate metadata. Emit `equipment_class` + `components` + a confidence and
  rationale. **A human confirms** (checkpoint §4.10). Capture `physics_params` here (bearing geometry,
  RPM source tag) where the class needs them — prompt the user for what can't be inferred.
- **Label-availability detection:** determine, per machine, whether the data contains any failure/
  repair/maintenance events. This drives the framing router. Sources of labels: explicit failure
  flags, maintenance/work-order logs, downtime records, derivable run-to-failure cycles, **or the
  Kinesis `execution.outcomes` stream `[v2]`**.

### 4.3 Problem-framing router (the brain)
Pure decision logic; fully specifiable without data. Per machine:

```
has_failure_labels?
├── no  → ANOMALY DETECTION
│         (learn "normal", flag deviations; output is anomaly score + context,
│          explicitly NOT a failure prediction)
│         [v2] still emits physics-based fault-frequency flags where the class supports them —
│         these are deterministic and do not require labels.
└── yes → has run-to-failure sequences (full degradation cycles)?
          ├── no  → CLASSIFICATION  ("will fail within horizon N?")
          │          handle heavy class imbalance; optimize recall@precision-floor
          │          [v2] train per-CLASS on pooled labels across same-class assets (§4.5)
          └── yes → RUL REGRESSION  (remaining useful life)
                     also consider SURVIVAL ANALYSIS (time-to-event w/ censoring)
```
The router records *why* it chose a framing (for provenance) and routes to a human for confirmation.

**`[v2]` Graduation.** Framing is **not** fixed at onboarding. As the label loop (§4.11) accumulates
events for an asset, the router re-evaluates and the asset graduates anomaly → classification → RUL.
The current framing and the data that would unlock the next level are recorded in provenance.

### 4.4 Feature layer (point-in-time correct, shared)
- **Sub-layers:**
  1. **Semantic → feature templates.** Features are defined **per role**, not per raw tag. Example:
     any `vibration` role → spectral kurtosis, envelope RMS, band energies over the trailing window;
     any `temperature` role → rolling mean/slope/trend; etc. A machine missing a role simply has that
     feature **explicitly absent** (not zero-filled).
  2. **Physics-derived features `[v2]`.** Driven by the asset's equipment class + `physics_params`.
     For rotating equipment, compute bearing **fault frequencies** from geometry + shaft RPM —
     **BPFO** (outer race), **BPFI** (inner race), **BSF** (ball spin), **FTF** (cage) — and extract
     **envelope-spectrum energy at and around each**, plus sidebands. Also: 1×/2×/3× running-speed
     harmonics (imbalance/misalignment/looseness), and temperature delta-vs-baseline. These features:
     (a) need **zero training data**, (b) are **explainable** ("energy elevated at BPFO ⇒ outer-race
     wear"), and (c) **transfer across customers** unchanged — only the asset parameters differ.
     Where physics features exist, the model layer prefers them and the explanation layer cites them.
  3. **Point-in-time computation.** Use as-of joins; account for ingestion lag. A feature timestamped
     `t` may only use data that had arrived by `t`.
- **Single code path** used by both training (batch over history) and inference (latest window). This
  is mandatory to avoid training/serving skew. **The physics sub-layer obeys the same rule** — same
  code in train and serve.
- **Trailing window, not single reading.** Inference fetches a window of recent history sufficient to
  compute every feature (e.g. if a feature is a 1-hour rolling stat, fetch ≥1 hour). PdM is about
  trend/trajectory, not instantaneous value.

### 4.5 Model layer
Model choice follows the framing (mechanical once framing + features are set):

| Framing | Default model | Scope `[v2]` | Notes |
|---|---|---|---|
| Anomaly detection, low-dim | Isolation Forest / PCA reconstruction error | **per asset** | learns *this machine's* normal; needs only "normal" data |
| Anomaly detection, high-dim/sequential | Autoencoder / LSTM-autoencoder | **per asset** | reconstruction error as score |
| Classification (tabular features) | **LightGBM / XGBoost** (default) | **per class, pooled** | handles missing features natively, interpretable; dominates real-world PdM |
| RUL regression (engineered features) | Gradient boosting | **per class, pooled** | strong baseline; often beats deep nets on limited data |
| RUL regression (raw sequences, ample data) | Temporal CNN / Transformer (PyTorch) | **per class, pooled** | only when data volume justifies |
| Time-to-event with censoring | Cox PH / Weibull AFT (`lifelines`) | **per class, pooled** | often the statistically correct framing; don't skip |

- **Scope rationale `[v2]`.** The two framings need *different* data, so they scope differently:
  - **Anomaly (unsupervised)** needs *this machine's normal* — abundant and local → **per-asset
    instance.** A shared anomaly model drowns in false alarms because "normal" differs per machine.
  - **Supervised (classification/RUL)** needs *failure examples* — rare → **pool labels across all
    same-class assets** (within a customer, and across customers where governance permits — §5a),
    then **calibrate thresholds per asset.** Pooling is the primary escape from cold-start; without
    it you may never accumulate enough rare-failure examples to learn at all.
  - **Asset groups.** Where many identical assets run the same duty, an anomaly model **may** be
    trained on the pooled group with per-unit threshold calibration. Granularity is "per asset *or*
    per homogeneous group," whichever yields enough clean data.
- **Gradient-boosted trees are the default** for labeled tabular PdM precisely because they tolerate
  missing features — essential when machines have different sensor sets.
- **Uncertainty quantification is required** on every model: prediction intervals (e.g. conformal
  prediction via MAPIE) or model-native uncertainty. No naked point estimates.

### 4.6 Validation harness (research-grade now, ops-grade later)
- **Time-based splits only.** No random shuffling of time series.
- **Split by asset *and* by time `[v2]`.** For pooled per-class models, hold out **entire unseen
  assets** (group split) in addition to future-time splits, so reported numbers reflect
  generalization to machines the model has never seen — not memorization of known units.
- **Automated leakage check** before any metric is trusted: verify temporal ordering; verify no
  feature uses post-timestamp data; flag suspiciously good metrics as likely leakage.
- **Metrics:** recall (failure class), precision, lead time distribution, false-alarm rate. Accuracy
  may be reported but is never the optimization target. **`[v2]`** Report a cost-weighted
  missed-failure-vs-false-alarm score; treat the false-alarm rate as a trust budget.
- **Reproducibility:** seeded runs, versioned configs, deterministic pipelines.
- **Prove on public benchmarks first:** wire the full pipeline against **NASA C-MAPSS** (RUL) and
  **CWRU bearing dataset** (fault classification) before touching real plant data. Replay the
  benchmark **row-by-row in timestamp order** through the same as-of feature layer the live DB will
  use, to validate streaming/point-in-time logic offline. When the real DB arrives, swap the replay
  source for the live connection — nothing else changes. **`[v2]`** CWRU also validates the physics
  feature layer: BPFO/BPFI/BSF features should separate the seeded fault classes with little or no
  learning, which is your fastest end-to-end confidence check.

### 4.7 Inference path (the "click")
- Triggered on demand. Steps: fetch latest trailing window for the machine from the data source →
  run through the shared feature layer (**incl. physics features `[v2]`**) → run the **frozen**
  validated model → attach uncertainty + data-quality note + provenance → return prediction object.
- Must return in **seconds**. It is pure inference; it never trains.
- New data is incorporated **as inference input** (the window reads the newest data), not by
  relearning. This is how "later click uses old + new data" is satisfied cheaply.

### 4.8 Background retraining
- **Per-machine cadence** (e.g. baseline every 1–3 months; do NOT hardcode a single global timer —
  store cadence as a per-machine setting). Calibrate actual periods per machine once data reveals
  each machine's drift rate and failure frequency.
- **Triggers:** scheduled cadence (floor) **OR** drift detected **OR** a meaningful batch of new
  failures accumulated — whichever fires first. **`[v2]`** The "new failures" trigger is fed by the
  label-graduation loop (§4.11); a batch of fresh work-order labels for a class is the *most*
  valuable retrain signal and may also trigger a **framing graduation** (§4.3).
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
- LLM responsibilities (reasoning, not modeling): tag→role mapping for ambiguous tags; **asset→class
  mapping `[v2]`**; explaining the chosen framing; converting model output (anomaly score /
  probability / RUL + SHAP **+ physics fault-frequency findings `[v2]`**) into a plain-language
  maintenance recommendation for a technician; generating/validating per-machine pipeline config.
- **RAG-enriched explanation `[v2]`:** the recommendation step retrieves from the Kinesis knowledge
  graph (**Neo4j + Qdrant Graph RAG**) — similar past failures, this asset's maintenance history,
  relevant manual sections — so the output is "elevated BPFO on Mill-3 DE motor bearing, trending 3
  weeks, matches 6 of 9 prior outer-race cases; inspect at next changeover," not a bare score.
- Orchestration responsibilities (code, not LLM): manage per-machine pipelines, schedule inference,
  collect outputs, flag concerning machines, route to human checkpoints, **emit recommended actions
  to the Kinesis decision/execution layer `[v2]`**.

### 4.10 Human-in-the-loop checkpoints
At minimum: (a) confirm semantic tag→role mapping, **(a2) confirm asset→equipment-class mapping
`[v2]`**, (b) confirm problem framing per machine, (c) sanity-check labels, (d) sign off before any
prediction becomes a maintenance action. Design these in from the start; they are cheap now and
painful to retrofit.

### 4.11 Label-graduation loop (Kinesis outcomes) `[v2]`
The mechanism that turns Kinesis into a system that *gets smarter on its own* and the primary fix for
cold-start.

- **Source.** Consume `execution.outcomes` from Kinesis Kafka. Every completed work order, confirmed
  failure, part replacement, and **false-alarm dismissal** is a labelled event.
- **Label construction.** Join each outcome back to the asset's feature history at the relevant time
  (point-in-time correct — constraint 5) to build supervised examples: degradation windows preceding
  a confirmed failure (positive), healthy windows (negative), false-alarm windows (hard negatives —
  critical for driving down false-alarm rate).
- **Graduation.** When an asset/class crosses a label-count threshold, the framing router (§4.3)
  promotes it to the next level and retraining (§4.8) is triggered. Provenance records the
  transition.
- **Closed loop.** Detection (model) → explanation (RAG/LLM) → action (work order via execution
  services) → **outcome (this loop)** → better labels → better model. This is exactly Kinesis's
  existing `execution.outcomes → re-ingest` data loop; the PdM agent is one consumer of it.
- **Governance.** Cross-customer label pooling (§5a) is opt-in per customer and must respect data-
  isolation contracts; default is within-customer pooling only.

---

## 5. The output contract (define/implement first)

Every prediction the system emits is a structured object, never a bare number:

```json
{
  "machine_id": "string",
  "equipment_class": "string [v2]",
  "timestamp": "ISO-8601 (instant the prediction was made)",
  "framing": "anomaly_detection | classification | rul_regression | survival",
  "prediction": {
    "type": "failure_probability | rul_estimate | anomaly_score",
    "value": "number",
    "interval": { "low": "number", "high": "number", "confidence": 0.8 },
    "horizon": "e.g. '14 days' (for classification/RUL)"
  },
  "physics_findings": [
    { "fault_mode": "bearing_outer_race", "evidence": "BPFO envelope energy +6dB vs baseline",
      "frequency_hz": 0, "severity": "low|medium|high" }
  ],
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
    "model_scope": "per_asset | per_class_pooled [v2]",
    "features_used": ["..."],
    "history_span_backing_model": "e.g. '14 months'",
    "trained_at": "ISO-8601"
  },
  "graduation": {
    "current_level": "anomaly | classification | rul [v2]",
    "next_level_unlocks_when": "e.g. '≥12 confirmed failures on this class'"
  },
  "abstained": "bool",
  "abstain_reason": "string | null",
  "recommendation": "human-readable text (LLM-generated, RAG-enriched, reviewed)"
}
```

The fields tagged `[v2]` (`equipment_class`, `physics_findings`, `model_scope`, `graduation`) are
additive — the original contract is unchanged. Build this contract **first**. Every downstream
component must produce/respect it.

---

## 5a. Cross-asset / cross-customer learning `[v2]`

- **Within a customer:** supervised models pool labels across all same-class assets by default. This
  is the main lever against rare-failure scarcity.
- **Across customers:** optional and governed. Two safe patterns, in order of preference:
  1. **Transfer learning** — a class-level base model trained on the pooled fleet, then fine-tuned /
     threshold-calibrated per customer and per asset. Ships value to new customers on day one.
  2. **Federated / parameter-only sharing** — where raw-data sharing is contractually impossible,
     share model parameters or gradients, not data.
- **Default posture:** within-customer pooling only; cross-customer sharing is opt-in, documented in
  the customer contract, and reflected in `provenance.model_scope`.
- **Anomaly models are never pooled across customers** — "normal" is too asset-specific to transfer.

---

## 6. Build order (do not skip ahead)

1. **Output contract** (§5, incl. `[v2]` fields) — written and implemented as the shared type first.
2. **Equipment-class ontology `[v2]`** (§3a) — schema + one populated class (rotating equipment) +
   plugin interface. Pure config/logic, no data needed.
3. **Problem-framing router** (§4.3) — pure logic, no data needed.
4. **Ingestion layer + canonical record** (§4.1) — CSV + JSON + DB readers (+ `KafkaReader` `[v2]`).
5. **Profiling + semantic mapping** (§4.2) — tag→role, **asset→class `[v2]`**, label-availability.
6. **Shared, point-in-time feature layer** (§4.4) — one code path, role templates **+ physics
   sub-layer `[v2]`**.
7. **Validation harness + leakage checks** (§4.6) — wired against C-MAPSS and CWRU; **CWRU also
   proves the physics features `[v2]`**; **add by-asset group splits `[v2]`**.
8. **Model layer** (§4.5) for ONE asset class first (rotating equipment: motors/pumps/fans), behind
   a plugin interface. Anomaly **per asset**; supervised **per class pooled `[v2]`**.
9. **Inference path** (§4.7) — replayed stream first, real DB/Kafka later (same code).
10. **Background retraining** (§4.8) — per-machine cadence + triggers.
11. **Label-graduation loop `[v2]`** (§4.11) — consume `execution.outcomes`, build labels, graduate.
12. **Agent orchestration via LiteLLM** (§4.9, incl. RAG explanation `[v2]`) + **human checkpoints**
    (§4.10).

Generalize to additional asset classes (electrical, hydraulic, …) only after one class works
end-to-end with defensible numbers.

---

## 7. Suggested tech stack

- **Language:** Python.
- **LLM abstraction:** **LiteLLM** (provider-agnostic; configure model/provider/keys in config).
- **Tabular models:** LightGBM / XGBoost. **Deep sequence models:** PyTorch.
- **Survival analysis:** lifelines. **Signal features:** scipy.signal, librosa.
- **Physics / bearing frequencies `[v2]`:** compute BPFO/BPFI/BSF/FTF from geometry + RPM (small
  deterministic module; no library needed, but `scipy.signal` for envelope/Hilbert analysis).
- **Uncertainty:** MAPIE (conformal prediction). **Explainability:** SHAP.
- **Ontology `[v2]`:** ISO 14224 / ISO 13374 as the reference taxonomy; store as config + DB tables.
- **Explanation RAG `[v2]`:** Kinesis Graph RAG (Neo4j + Qdrant) — reuse, do not rebuild.
- **Validation:** scikit-learn time-series splitters; custom leakage checks; group (by-asset) splits.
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
- **`[v2]`** Label-count thresholds that trigger framing graduation (anomaly → classification → RUL),
  per class.
- **`[v2]`** Per-asset alert thresholds (the trust budget) — calibrated against the false-alarm rate
  each plant will tolerate.
- **`[v2]`** Cross-customer pooling policy per customer (off / transfer-learning / federated).

Architect so each of these is a configurable per-machine (or per-class/per-customer) setting, not a
hardcoded global constant.

---

## Appendix A — Summary of `[v2]` changes vs. the original spec

| # | Addition | Where | Why |
|---|---|---|---|
| 1 | Equipment-class **ontology** (ISO 14224/13374) | §0, §3a, §4.2 | Turns a single-plant deployment into a product for any manufacturer; drives templates, physics params, pooling. |
| 2 | **Physics-first features** (bearing fault frequencies) | §2.10, §4.4.2, §4.6 | Highest-value, explainable, zero-training-data signal for rotating gear; transfers across customers unchanged. |
| 3 | **Per-class pooled** supervised models (+ transfer/federated) | §4.5, §5a | The escape from rare-failure cold-start; the original scoped everything per-machine. |
| 4 | **Label-graduation loop** via Kinesis `execution.outcomes` | §2.11, §3, §4.11 | Makes label acquisition a designed product mechanism, not an assumption; powers graduation + retraining. |
| 5 | **RAG-enriched explanation** (Neo4j + Qdrant) | §3, §4.9 | Turns scores into operator-actionable, trust-building recommendations using existing Kinesis assets. |
| 6 | **By-asset group validation** + cost-weighted trust budget | §4.6 | Proves generalization to *unseen machines*, not memorization; protects against false-alarm-driven distrust. |
| 7 | **Kafka ingestion** + output-contract additions | §4.1, §5 | Native Kinesis integration; richer, still-additive prediction object. |

Everything **not** tagged `[v2]` is retained from the original spec verbatim or near-verbatim — its
constraints, output contract, inference/retrain split, point-in-time discipline, and benchmark-first
validation are the load-bearing skeleton of this document.
