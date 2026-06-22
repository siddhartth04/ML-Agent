"""
PdM Agent — Streamlit frontend.

Run with:
    streamlit run frontend/app.py

Tabs:
  1. Physics Calculator  — bearing fault frequencies from geometry (zero deps, instant)
  2. Data Profiler       — upload CSV, see per-sensor profiling + tag→role mapping
  3. Predict             — onboard an asset, train a quick model, run a prediction
  4. CWRU Benchmark      — run the end-to-end physics + classification benchmark
"""

from __future__ import annotations

import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

warnings.filterwarnings("ignore")

# Make the project importable when run via `streamlit run frontend/app.py`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="PdM Agent — Kinesis",
    page_icon="🔧",
    layout="wide",
)

# ──────────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────────
st.sidebar.title("🔧 PdM Agent")
st.sidebar.caption("Predictive Maintenance · Kinesis platform")
page = st.sidebar.radio(
    "Navigate",
    ["Physics Calculator", "Data Profiler", "Predict", "CWRU Benchmark", "About"],
)
st.sidebar.markdown("---")
st.sidebar.caption(
    "Constraints honoured:\n\n"
    "• No failure prediction without failure history\n\n"
    "• Abstain is a valid output\n\n"
    "• Physics before learning\n\n"
    "• Point-in-time correctness"
)


# ══════════════════════════════════════════════════════════════════════════
# 1. PHYSICS CALCULATOR
# ══════════════════════════════════════════════════════════════════════════
def physics_calculator() -> None:
    from pdm_agent.features.physics.bearing_frequencies import (
        compute_bearing_fault_frequencies,
    )

    st.header("Bearing Fault Frequency Calculator")
    st.write(
        "Deterministic physics — **zero training data required**. "
        "These frequencies transfer across customers unchanged; only the geometry differs."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Shaft")
        rpm = st.number_input("Shaft speed (RPM)", value=1797.0, min_value=0.0, step=10.0)
        st.subheader("Bearing geometry")
        n_balls = st.number_input("Number of rolling elements", value=9, min_value=1, step=1)
        ball_dia = st.number_input("Ball diameter", value=0.3126, min_value=0.0, format="%.4f")
        pitch_dia = st.number_input("Pitch diameter", value=1.537, min_value=0.0, format="%.4f")
        contact_angle = st.number_input("Contact angle (deg)", value=15.17, format="%.2f")

    freqs = compute_bearing_fault_frequencies(
        rpm=rpm,
        n_balls=int(n_balls),
        ball_diameter=ball_dia,
        pitch_diameter=pitch_dia,
        contact_angle_deg=contact_angle,
    )

    with col2:
        st.subheader("Characteristic defect frequencies")
        st.metric("BPFO — Outer race", f"{freqs.bpfo_hz:.2f} Hz" if freqs.bpfo_hz else "—")
        st.metric("BPFI — Inner race", f"{freqs.bpfi_hz:.2f} Hz" if freqs.bpfi_hz else "—")
        st.metric("BSF — Ball spin", f"{freqs.bsf_hz:.2f} Hz" if freqs.bsf_hz else "—")
        st.metric("FTF — Cage", f"{freqs.ftf_hz:.2f} Hz" if freqs.ftf_hz else "—")

    st.info(
        "Defaults are the CWRU 6205-2RS SKF bearing. At 1797 RPM expect "
        "BPFO≈108.3, BPFI≈161.2, BSF≈70.8, FTF≈12.0 Hz."
    )

    # Visualise the frequencies on a spectrum axis
    try:
        import plotly.graph_objects as go

        fig = go.Figure()
        bands = [
            ("BPFO", freqs.bpfo_hz, "#e74c3c"),
            ("BPFI", freqs.bpfi_hz, "#3498db"),
            ("BSF", freqs.bsf_hz, "#2ecc71"),
            ("FTF", freqs.ftf_hz, "#f39c12"),
        ]
        for name, hz, color in bands:
            if hz:
                fig.add_trace(
                    go.Scatter(
                        x=[hz, hz], y=[0, 1], mode="lines",
                        line=dict(color=color, width=3), name=f"{name} ({hz:.1f} Hz)",
                    )
                )
        fig.update_layout(
            title="Fault frequencies on the spectrum",
            xaxis_title="Frequency (Hz)", yaxis=dict(visible=False),
            height=300, margin=dict(t=40, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)
    except Exception:
        pass


# ──────────────────────────────────────────────────────────────────────────
# CSV helper — resolves timestamp column interactively if needed
# ──────────────────────────────────────────────────────────────────────────
def _csv_reader_for(uploaded_file, machine_id: str, key_prefix: str = ""):
    """
    Returns a CsvReader with the correct timestamp_col.
    If auto-detection would fail (no known alias in headers), renders a
    selectbox so the user can pick the right column — then returns None to
    signal 'wait for user selection'.
    """
    import csv
    import io
    from pdm_agent.ingestion.csv_reader import CsvReader

    _TS_ALIASES = {
        "timestamp", "time", "datetime", "date_time", "ts",
        "date", "recorded_at", "event_time", "time_stamp",
    }

    raw = uploaded_file.getvalue().decode("utf-8-sig", errors="replace")
    sample = io.StringIO(raw)
    headers = next(csv.reader(sample), [])
    headers_lower = {h.lower(): h for h in headers}

    # Check if auto-detect will succeed
    matched = next((headers_lower[a] for a in _TS_ALIASES if a in headers_lower), None)
    if matched:
        return CsvReader(default_machine_id=machine_id, timestamp_col=matched)

    # Auto-detect will fail — ask the user
    if not headers:
        st.error("CSV appears empty or has no header row.")
        return None

    st.warning(
        f"Could not auto-detect the timestamp column. "
        f"Headers found: `{', '.join(headers)}`"
    )
    chosen = st.selectbox(
        "Which column contains the timestamp?",
        options=headers,
        key=f"{key_prefix}_ts_col_select",
    )
    if not chosen:
        return None
    return CsvReader(default_machine_id=machine_id, timestamp_col=chosen)


# ══════════════════════════════════════════════════════════════════════════
# 2. DATA PROFILER
# ══════════════════════════════════════════════════════════════════════════
def data_profiler() -> None:
    from pdm_agent.ingestion.csv_reader import CsvReader
    from pdm_agent.ingestion.json_reader import JsonReader
    from pdm_agent.profiling.profiler import DataProfiler
    from pdm_agent.profiling.semantic_mapper import SemanticMapper

    st.header("Data Profiler & Semantic Mapping")
    st.write("Upload a sensor file. The agent profiles each sensor and maps tags → canonical roles (rule-based, no LLM key needed).")

    uploaded = st.file_uploader("Sensor data (CSV or JSON)", type=["csv", "json"])
    machine_id = st.text_input("Machine ID", value="DEMO-01")

    use_sample = st.checkbox("Use built-in sample data instead", value=not bool(uploaded))

    if not uploaded and not use_sample:
        st.info("Upload a file or tick the sample-data box.")
        return

    # Build records
    tmp_path = None
    if use_sample:
        records = _make_sample_records(machine_id)
    else:
        suffix = ".csv" if uploaded.name.lower().endswith(".csv") else ".json"
        tmp_path = ROOT / f"_upload_tmp{suffix}"
        tmp_path.write_bytes(uploaded.getvalue())
        if suffix == ".csv":
            reader = _csv_reader_for(uploaded, machine_id, key_prefix="profiler")
            if reader is None:
                return
        else:
            reader = JsonReader(default_machine_id=machine_id)
        records = reader.read_all(tmp_path)

    st.success(f"Loaded {len(records):,} records.")

    # Profile
    profile = DataProfiler().profile(records)

    c1, c2, c3 = st.columns(3)
    c1.metric("Sensors", len(profile.sensor_tags))
    c2.metric("Span (days)", f"{profile.span_days:.1f}" if profile.span_days else "—")
    c3.metric("Failure labels", "Yes" if profile.label_availability else "No")

    # Sensor profile table
    rows = []
    for tag, sp in profile.sensor_profiles.items():
        rows.append({
            "sensor_tag": tag,
            "samples": sp.sample_count,
            "rate_hz": round(sp.median_hz, 4) if sp.median_hz else None,
            "mean": round(sp.mean_value, 3),
            "std": round(sp.std_value, 3),
            "missing_%": round(sp.missingness_fraction * 100, 1),
            "gaps": sp.gap_count,
            "type": "waveform" if sp.is_waveform else "trend" if sp.is_pre_aggregated else "mixed",
        })
    st.subheader("Per-sensor profile")
    st.dataframe(pd.DataFrame(rows), use_container_width=True)

    # Semantic mapping
    st.subheader("Tag → role mapping (rule-based)")
    mapper = SemanticMapper()
    tag_maps = mapper.map_tags(profile.sensor_profiles, use_llm=False)
    map_rows = [
        {"sensor_tag": t, "role": m.canonical_role, "confidence": m.confidence, "rationale": m.rationale}
        for t, m in tag_maps.items()
    ]
    st.dataframe(pd.DataFrame(map_rows), use_container_width=True)

    framing_hint = (
        "Has failure labels → classification/RUL possible."
        if profile.label_availability
        else "No failure labels → **anomaly detection only** (per constraint #1)."
    )
    st.info(f"Framing router would decide: {framing_hint}")

    if tmp_path and tmp_path.exists():
        tmp_path.unlink()


# ══════════════════════════════════════════════════════════════════════════
# 3. PREDICT
# ══════════════════════════════════════════════════════════════════════════
def predict_page() -> None:
    st.header("Run a Prediction")
    st.write(
        "**Train + save** a per-asset model on historical data, then **score new data** "
        "from a different period against that frozen model — the train-once / score-many "
        "pattern (zone 6 + 7 of the Kinesis architecture)."
    )

    mode = st.radio(
        "Mode",
        ["🔧 Train + save model", "📈 Score new data (load saved model)"],
        horizontal=True,
    )

    machine_id = st.text_input("Machine ID", value="GEARBOX-01")
    uploaded = st.file_uploader("Sensor CSV", type=["csv"])
    use_llm = st.checkbox("Generate LLM recommendation (needs AZURE_AI_API_KEY in .env)", value=False)

    if mode.startswith("🔧"):
        _predict_train_mode(uploaded, machine_id, use_llm)
    else:
        _predict_score_mode(uploaded, machine_id, use_llm)


def _predict_train_mode(uploaded, machine_id: str, use_llm: bool) -> None:
    from pdm_agent.contracts.prediction import Framing
    from pdm_agent.features.pipeline import FeaturePipeline
    from pdm_agent.models.anomaly.isolation_forest import IsolationForestAnomalyModel
    from pdm_agent.models.registry import ModelRegistry
    from pdm_agent.inference.engine import InferenceEngine
    from pdm_agent.ontology.schema import Asset, BearingGeometry, PhysicsParams
    from pdm_agent.routing.framing_router import FramingRouter, LabelSummary
    from pdm_agent.ingestion.csv_reader import CsvReader
    from pdm_agent.profiling.profiler import DataProfiler
    from pdm_agent.profiling.semantic_mapper import SemanticMapper

    failure_col = st.text_input("Failure flag column (leave blank if none)", value="FAILURE_FLAG")

    st.subheader("Bearing geometry (optional — enables physics features)")
    use_physics = st.checkbox("Enable physics features", value=False)
    n_balls = ball_dia = pitch_dia = contact_angle = None
    if use_physics:
        pc = st.columns(4)
        n_balls = pc[0].number_input("Balls", value=9, min_value=1)
        ball_dia = pc[1].number_input("Ball dia (in)", value=0.3126, format="%.4f")
        pitch_dia = pc[2].number_input("Pitch dia (in)", value=1.537, format="%.4f")
        contact_angle = pc[3].number_input("Contact angle", value=15.17, format="%.2f")

    if not st.button("Train & Save model", type="primary"):
        return
    if not uploaded:
        st.error("Please upload a CSV file first.")
        return

    tmp = ROOT / "_predict_upload.csv"
    tmp.write_bytes(uploaded.getvalue())

    reader = _csv_reader_for(uploaded, machine_id, key_prefix="train")
    if reader is None:
        return
    with st.spinner("Reading and profiling sensors..."):
        records = reader.read_all(tmp)
    if not records:
        st.error("No records parsed. Check CSV format.")
        tmp.unlink(missing_ok=True)
        return
    st.success(f"Loaded {len(records):,} records from {len({r.sensor_tag for r in records})} sensors.")

    # Profile + map tags
    with st.spinner("Mapping sensor tags to canonical roles..."):
        profile = DataProfiler().profile(records)
        tag_maps = SemanticMapper().map_tags(profile.sensor_profiles, use_llm=False)
    role_map = {tag: m.canonical_role for tag, m in tag_maps.items() if m.is_mapped}
    st.subheader("Tag → role mapping")
    st.dataframe(pd.DataFrame([
        {"sensor_tag": t, "role": m.canonical_role, "confidence": m.confidence}
        for t, m in tag_maps.items()
    ]), use_container_width=True)

    # Physics params
    physics_params = None
    if use_physics:
        physics_params = PhysicsParams(
            nominal_rpm=1480.0,
            bearing=BearingGeometry(
                n_balls=int(n_balls), ball_diameter=ball_dia,
                pitch_diameter=pitch_dia, contact_angle_deg=contact_angle,
            ),
        )

    pipeline = FeaturePipeline(
        role_map=role_map, physics_enabled=use_physics, physics_params=physics_params
    )

    # Separate normal (training) rows from failure rows
    raw_df = pd.read_csv(tmp)
    tmp.unlink(missing_ok=True)
    has_failure_col = bool(failure_col) and failure_col in raw_df.columns
    normal_records = [r for r in records if r.sensor_tag != failure_col]
    all_ts = sorted({r.timestamp for r in normal_records})

    if has_failure_col:
        n_norm = int((raw_df[failure_col] == 0).sum())
        n_fail = int((raw_df[failure_col] != 0).sum())
        st.info(f"Failure column `{failure_col}`: {n_norm} normal rows, {n_fail} failure rows.")
        ts_col = raw_df.columns[0]
        ts_to_flag = dict(zip(
            pd.to_datetime(raw_df[ts_col]).astype(str).str[:19],
            raw_df[failure_col].values,
        ))
        train_records = [r for r in normal_records if ts_to_flag.get(str(r.timestamp)[:19], 0) == 0]
    else:
        cutoff_ts = all_ts[int(len(all_ts) * 0.75)]
        train_records = [r for r in normal_records if r.timestamp < cutoff_ts]
        st.info("No failure column — using first 75% of rows as normal training data.")

    if not train_records:
        st.error("Could not separate normal training records.")
        return

    # Determine feature schema from a full-window compute
    ref_frame = pipeline.compute(train_records, as_of=max(r.timestamp for r in train_records))
    if not ref_frame.feature_vector:
        st.error("Feature pipeline returned empty vector. Check tag→role mapping.")
        return
    feature_names = list(ref_frame.feature_vector.keys())

    # Build training snapshots
    with st.spinner("Building per-timestamp feature matrix..."):
        train_X, _, _ = _feature_matrix(train_records, pipeline, feature_names, n_points=100)
    if len(train_X) < 5:
        st.warning(f"Only {len(train_X)} training snapshots — model may be unreliable.")

    with st.spinner(f"Training Isolation Forest on {len(train_X)} normal snapshots..."):
        model = IsolationForestAnomalyModel(n_estimators=200, contamination=0.05)
        model.fit(train_X, feature_names=feature_names)

    st.success(f"Trained on **{len(train_X)}** snapshots × **{len(feature_names)}** features.")
    st.write("Features used:", feature_names)

    # Persist the frozen bundle (model + feature config) to disk
    path = _save_model_bundle(machine_id, model, role_map, physics_params, feature_names, len(train_X))
    st.success(
        f"💾 Model saved to `{path.name}`. Switch to **Score new data** mode and upload a "
        f"different-period CSV for the same machine ID (`{machine_id}`) to test it."
    )

    # Score the latest window of this same file for a quick sanity check
    score_records = normal_records[-max(1, len(normal_records) // 10):]
    test_frame = pipeline.compute(score_records, as_of=max(r.timestamp for r in score_records))

    registry = ModelRegistry()
    registry.stage((machine_id, Framing.anomaly_detection), model)
    registry.promote((machine_id, Framing.anomaly_detection))
    engine = InferenceEngine(model_registry=registry, abstain_threshold=0.4)
    router = FramingRouter()
    ls = LabelSummary()
    asset_kwargs = dict(asset_id=machine_id, customer_id="demo", equipment_class="rotating_equipment")
    if physics_params is not None:
        asset_kwargs["physics_params"] = physics_params
    pred = engine.predict(
        asset=Asset(**asset_kwargs),
        feature_frame=test_frame,
        framing_decision=router.decide(ls, equipment_class="rotating_equipment"),
        label_summary_for_graduation=router.graduation_status(ls),
    )
    if use_llm and not pred.abstained:
        pred = _attach_llm_recommendation(pred, machine_id, feature_names)

    st.subheader("Sanity check — latest window of training file")
    _render_prediction(pred, len(feature_names))


def _predict_score_mode(uploaded, machine_id: str, use_llm: bool) -> None:
    from pdm_agent.contracts.prediction import Framing
    from pdm_agent.models.registry import ModelRegistry
    from pdm_agent.inference.engine import InferenceEngine
    from pdm_agent.ontology.schema import Asset
    from pdm_agent.routing.framing_router import FramingRouter, LabelSummary
    from pdm_agent.ingestion.csv_reader import CsvReader

    saved = _list_saved_models()
    if not saved:
        st.warning("No saved models yet. Train and save a model first (🔧 mode).")
        return
    st.caption(f"Saved models available: {', '.join(saved)}")
    if machine_id not in saved:
        st.error(f"No saved model for machine `{machine_id}`. Available: {', '.join(saved)}")
        return

    if not st.button("Score new data", type="primary"):
        return
    if not uploaded:
        st.error("Please upload a CSV file first.")
        return

    # Load frozen model + its feature config
    loaded = _load_model_bundle(machine_id)
    if loaded is None:
        st.error("Failed to load saved model bundle.")
        return
    model, manifest, pipeline, physics_params = loaded
    feature_names = manifest["feature_names"]
    st.info(
        f"Loaded model trained {manifest['trained_at'][:19]} on "
        f"{manifest['n_train_snapshots']} snapshots × {len(feature_names)} features."
    )

    tmp = ROOT / "_score_upload.csv"
    tmp.write_bytes(uploaded.getvalue())
    reader = _csv_reader_for(uploaded, machine_id, key_prefix="score")
    if reader is None:
        return
    with st.spinner("Reading new data..."):
        records = reader.read_all(tmp)
    tmp.unlink(missing_ok=True)
    if not records:
        st.error("No records parsed. Check CSV format.")
        return

    new_sensors = {r.sensor_tag for r in records}
    expected = set(manifest["role_map"].keys())
    missing = expected - new_sensors
    if missing:
        st.warning(
            f"New file is missing {len(missing)} sensor(s) the model expects: "
            f"{', '.join(sorted(missing))}. Those features fall back to 0 — scores may be less reliable."
        )

    # Build a score timeline across the whole new file
    with st.spinner("Computing features and scoring across the new file..."):
        X, timestamps, coverages = _feature_matrix(records, pipeline, feature_names, n_points=200)
        if len(X) == 0:
            st.error("Could not compute any feature windows from the new file.")
            return
        preds = model.predict_batch(X)
        scores = np.array([p.value for p in preds])

    # ── Timeline chart ────────────────────────────────────────────────────
    st.subheader("Anomaly score timeline (frozen model on new data)")
    try:
        import plotly.graph_objects as go
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=timestamps, y=scores, mode="lines+markers",
            line=dict(color="#3498db", width=2), name="anomaly score",
        ))
        fig.add_hline(y=0.7, line=dict(color="#e74c3c", dash="dash"),
                      annotation_text="high (0.70)")
        fig.add_hline(y=0.4, line=dict(color="#f39c12", dash="dash"),
                      annotation_text="medium (0.40)")
        above = scores > 0.7
        if above.any():
            fig.add_trace(go.Scatter(
                x=[t for t, a in zip(timestamps, above) if a],
                y=scores[above], mode="markers",
                marker=dict(color="#e74c3c", size=9), name="alert",
            ))
        fig.update_layout(
            xaxis_title="time", yaxis_title="anomaly score", yaxis=dict(range=[0, 1]),
            height=380, margin=dict(t=30, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)
    except Exception:
        st.line_chart(pd.DataFrame({"anomaly_score": scores}, index=timestamps))

    # ── Summary ───────────────────────────────────────────────────────────
    n_alert = int((scores > 0.7).sum())
    first_alert = next((t for t, s in zip(timestamps, scores) if s > 0.7), None)
    cc = st.columns(4)
    cc[0].metric("Windows scored", len(scores))
    cc[1].metric("Max score", f"{scores.max():.3f}")
    cc[2].metric("Windows in alert", f"{n_alert} ({100*n_alert/len(scores):.0f}%)")
    cc[3].metric("First alert", str(first_alert)[:19] if first_alert else "—")

    # ── Full PredictionObject for the latest window (with abstain logic) ──
    registry = ModelRegistry()
    registry.stage((machine_id, Framing.anomaly_detection), model)
    registry.promote((machine_id, Framing.anomaly_detection))
    engine = InferenceEngine(model_registry=registry, abstain_threshold=0.4)
    router = FramingRouter()
    ls = LabelSummary()
    last_ts = max(r.timestamp for r in records)
    test_frame = pipeline.compute(records, as_of=last_ts)
    asset_kwargs = dict(asset_id=machine_id, customer_id="demo", equipment_class="rotating_equipment")
    if physics_params is not None:
        asset_kwargs["physics_params"] = physics_params
    pred = engine.predict(
        asset=Asset(**asset_kwargs),
        feature_frame=test_frame,
        framing_decision=router.decide(ls, equipment_class="rotating_equipment"),
        label_summary_for_graduation=router.graduation_status(ls),
    )
    if use_llm and not pred.abstained:
        pred = _attach_llm_recommendation(pred, machine_id, feature_names)

    st.subheader("Latest-window prediction (full contract)")
    _render_prediction(pred, len(feature_names))


# ══════════════════════════════════════════════════════════════════════════
# 4. CWRU BENCHMARK
# ══════════════════════════════════════════════════════════════════════════
def cwru_benchmark_page() -> None:
    st.header("CWRU Bearing Benchmark")
    st.write(
        "Validates the **physics feature layer** end-to-end: BPFO/BPFI/BSF features "
        "separate the seeded fault classes — the fastest confidence check (§4.6)."
    )

    data_dir = ROOT / "data" / "cwru"
    have_data = (data_dir / "normal").exists() and any((data_dir / "normal").glob("*.mat"))

    if not have_data:
        st.error(
            f"CWRU data not found in {data_dir}. "
            "Run `python scripts/download_cwru.py` first."
        )
        return

    counts = {
        sub: len(list((data_dir / sub).glob("*.mat")))
        for sub in ("normal", "inner", "outer", "ball")
    }
    cc = st.columns(4)
    for i, (k, v) in enumerate(counts.items()):
        cc[i].metric(k, v)

    if not st.button("Run benchmark", type="primary"):
        return

    from pdm_agent.features.physics.rotating_equipment import RotatingEquipmentPhysics
    from benchmarks.cwru import CWRULoader, FAULT_CLASSES
    from pdm_agent.models.classification.lgbm_classifier import LGBMClassificationModel
    from pdm_agent.validation.harness import ValidationHarness

    loader = CWRULoader(data_dir=data_dir)

    st.subheader("Step 1 — Physics validation (no learning)")
    st.json(loader.physics_validation())

    with st.spinner("Extracting envelope-spectrum physics features from all segments..."):
        X, y, feature_names = loader.load_all()
    st.success(f"Extracted {len(X):,} segments × {len(feature_names)} features.")

    class_dist = {int(k): int((y == k).sum()) for k in np.unique(y)}
    st.write("Class distribution (0=normal, 1=inner, 2=outer, 3=ball):", class_dist)

    # Binary failure vs normal + group split validation
    y_bin = (y > 0).astype(int)
    df = pd.DataFrame(X, columns=feature_names)
    df["label"] = y_bin
    df["machine_id"] = [f"cwru_unit_{i % 10}" for i in range(len(X))]
    df = df.sort_values("machine_id").reset_index(drop=True)
    df["timestamp"] = pd.date_range("2020-01-01", periods=len(X), freq="1s")

    harness = ValidationHarness(model_id="lgbm_cwru", use_group_split=True, test_fraction=0.3)

    def factory(X_tr, y_tr):
        m = LGBMClassificationModel(n_estimators=200)
        m.fit(X_tr, y_tr, feature_names=feature_names)
        return m

    with st.spinner("Training LightGBM + group-split validation (held-out unseen units)..."):
        result = harness.validate(df, label_col="label", dataset_name="CWRU", model_fn=factory)

    st.subheader("Step 2 — Classification results")
    if result.metrics:
        m = result.metrics
        cc = st.columns(4)
        cc[0].metric("Recall (failure)", f"{m.recall_failure:.3f}")
        cc[1].metric("Precision", f"{m.precision_failure:.3f}")
        cc[2].metric("False-alarm rate", f"{m.false_alarm_rate:.3f}")
        cc[3].metric("AUC-ROC", f"{m.auc_roc:.3f}" if m.auc_roc else "—")
    st.code(result.summary())
    st.caption(
        "Near-perfect scores are expected here — CWRU faults are artificially seeded "
        "and produce very strong spectral signatures. On real plant data, expect lower "
        "recall and a meaningful false-alarm trade-off."
    )


# ══════════════════════════════════════════════════════════════════════════
# 5. ABOUT
# ══════════════════════════════════════════════════════════════════════════
def about_page() -> None:
    st.header("About")
    st.markdown(
        """
        **PdM Agent** — on-demand predictive maintenance for the Kinesis industrial platform.

        | Layer | What it does |
        |---|---|
        | Ontology | ISO 14224 equipment classes; rotating_equipment populated |
        | Ingestion | CSV / JSON / DB / Kafka → one canonical record |
        | Profiling | sensor stats + tag→role + asset→class (LLM-assisted) |
        | Framing router | anomaly → classification → RUL, by label availability |
        | Feature layer | role templates + physics (BPFO/BPFI/BSF/FTF), shared train/serve |
        | Models | IsolationForest, Autoencoder, LightGBM, GB-RUL, Weibull AFT |
        | Validation | time + group-asset splits, leakage checks, PdM metrics |
        | Inference | on-demand "click", frozen model, abstains when unsure |
        | Label loop | Kinesis outcomes → labels → framing graduation |

        Every prediction is a structured `PredictionObject` with uncertainty,
        data-quality, provenance, physics findings, and graduation status.
        """
    )


# ──────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────
def _make_sample_records(machine_id: str):
    """Synthesise a small multi-sensor dataset for the profiler demo."""
    from pdm_agent.ingestion.base import CanonicalRecord

    rng = np.random.default_rng(7)
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)
    records = []
    n = 500
    specs = [
        ("VIB_DE_RMS", "g", 0.4, 0.05),
        ("TEMP_BEARING", "degC", 70.0, 2.0),
        ("MOTOR_CURRENT_A", "A", 12.0, 0.5),
        ("SHAFT_RPM", "rpm", 1480.0, 5.0),
    ]
    from datetime import timedelta
    for i in range(n):
        ts = base + timedelta(minutes=i)
        for tag, unit, mean, std in specs:
            records.append(
                CanonicalRecord(
                    machine_id=machine_id, timestamp=ts, sensor_tag=tag,
                    value=float(rng.normal(mean, std)), unit=unit,
                )
            )
    return records


# ── Model persistence (mirrors MLflow staging→prod / model_metadata table) ──
def _model_store_dir():
    d = ROOT / "model_store"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _save_model_bundle(machine_id, model, role_map, physics_params, feature_names, n_train):
    """Persist the frozen model + the feature config needed to reproduce its inputs."""
    import json
    from pdm_agent.contracts.prediction import Framing
    from pdm_agent.models.registry import ModelRegistry

    registry = ModelRegistry(storage_dir=_model_store_dir())
    path = registry.save((machine_id, Framing.anomaly_detection), model)

    manifest = {
        "machine_id": machine_id,
        "framing": "anomaly_detection",
        "role_map": role_map,
        "feature_names": feature_names,
        "physics_enabled": physics_params is not None,
        "physics_params": physics_params.model_dump(mode="json") if physics_params else None,
        "trained_at": str(getattr(model, "trained_at", datetime.now(timezone.utc))),
        "n_train_snapshots": int(n_train),
    }
    manifest_path = _model_store_dir() / f"{machine_id}__anomaly_detection.manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return path


def _list_saved_models():
    return sorted(
        p.name.replace("__anomaly_detection.manifest.json", "")
        for p in _model_store_dir().glob("*__anomaly_detection.manifest.json")
    )


def _load_model_bundle(machine_id):
    """Returns (model, manifest, pipeline, physics_params) or None."""
    import json
    from pdm_agent.contracts.prediction import Framing
    from pdm_agent.models.registry import ModelRegistry
    from pdm_agent.features.pipeline import FeaturePipeline
    from pdm_agent.ontology.schema import PhysicsParams

    manifest_path = _model_store_dir() / f"{machine_id}__anomaly_detection.manifest.json"
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text())

    registry = ModelRegistry(storage_dir=_model_store_dir())
    model = registry.load((machine_id, Framing.anomaly_detection))
    if model is None:
        return None

    physics_params = (
        PhysicsParams(**manifest["physics_params"]) if manifest.get("physics_params") else None
    )
    pipeline = FeaturePipeline(
        role_map=manifest["role_map"],
        physics_enabled=manifest.get("physics_enabled", False),
        physics_params=physics_params,
    )
    return model, manifest, pipeline, physics_params


def _feature_matrix(records, pipeline, feature_names, n_points=150, window_seconds=3600):
    """
    Slide a FIXED trailing window across records and compute one feature row per
    eval point, aligned to feature_names. Returns (X, timestamps, coverages).

    A fixed trailing window (vs. cumulative) keeps whole-window stats stationary,
    so feature distributions are comparable between the training file and a new
    file — this is also the "online feature vector" semantics of the Feast/Redis
    serving layer. The same helper is used for training snapshots and scoring, so
    train/serve feature distributions match (constraint §4.4).
    """
    from datetime import timedelta

    ts_list = sorted({r.timestamp for r in records})
    if len(ts_list) <= 1:
        return np.empty((0, len(feature_names))), [], []
    window = timedelta(seconds=window_seconds)
    # Start once a full trailing window of history exists
    start_ts = ts_list[0] + window
    eval_ts = [t for t in ts_list if t >= start_ts] or ts_list[-1:]
    step = max(1, len(eval_ts) // n_points)
    rows, timestamps, coverages = [], [], []
    for ts in eval_ts[::step]:
        lo = ts - window
        recs = [r for r in records if lo <= r.timestamp <= ts]
        f = pipeline.compute(recs, as_of=ts)
        if f.feature_vector:
            rows.append([f.feature_vector.get(k, 0.0) for k in feature_names])
            timestamps.append(ts)
            coverages.append(f.window_coverage)
    return np.array(rows), timestamps, coverages


def _attach_llm_recommendation(pred, machine_id, feature_names):
    """Call the configured LLM (DeepSeek via Azure) and attach a recommendation."""
    try:
        import litellm
        from pdm_agent.config.settings import get_settings
        s = get_settings()
        prompt = (
            f"You are a predictive maintenance expert. An anomaly detection model scored "
            f"this asset:\n  Machine: {machine_id}\n"
            f"  Anomaly score: {pred.prediction.value:.3f} (0=normal, 1=failure)\n"
            f"  Confidence: {pred.uncertainty.confidence:.2f}\n"
            f"  Features: {feature_names[:5]}\n"
            f"Provide a 2-sentence maintenance recommendation."
        )
        kwargs = dict(
            model=s.litellm_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=s.litellm_temperature, max_tokens=200,
        )
        if s.litellm_api_key:
            kwargs["api_key"] = s.litellm_api_key
        if s.litellm_api_base:
            kwargs["api_base"] = s.litellm_api_base
        resp = litellm.completion(**kwargs)
        return pred.model_copy(update={"recommendation": resp.choices[0].message.content or ""})
    except Exception as exc:
        st.warning(f"LLM call failed: {exc}")
        return pred


def _render_prediction(pred, n_features):
    """Shared renderer for a PredictionObject."""
    if pred.abstained:
        st.warning(f"ABSTAINED — {pred.abstain_reason}")
    else:
        score = pred.prediction.value
        color = "🔴" if score > 0.7 else "🟡" if score > 0.4 else "🟢"
        cc = st.columns(4)
        cc[0].metric(f"{color} Anomaly score", f"{score:.3f}")
        cc[1].metric("Confidence", f"{pred.uncertainty.confidence:.2f}")
        cc[2].metric("Framing", pred.framing.value)
        cc[3].metric("Features used", n_features)
        st.write(
            f"**Interval:** [{pred.prediction.interval.low:.3f}, "
            f"{pred.prediction.interval.high:.3f}] @ {pred.prediction.interval.confidence:.0%}"
        )
        if pred.physics_findings:
            st.subheader("Physics findings")
            for f in pred.physics_findings:
                st.warning(f"**{f.fault_type}** — {f.description} (severity: {f.severity})")
        if pred.recommendation:
            st.subheader("LLM Recommendation")
            st.info(pred.recommendation)
    with st.expander("Full structured output (JSON)"):
        st.json(pred.model_dump(mode="json"))


# ──────────────────────────────────────────────────────────────────────────
# Router
# ──────────────────────────────────────────────────────────────────────────
if page == "Physics Calculator":
    physics_calculator()
elif page == "Data Profiler":
    data_profiler()
elif page == "Predict":
    predict_page()
elif page == "CWRU Benchmark":
    cwru_benchmark_page()
else:
    about_page()
