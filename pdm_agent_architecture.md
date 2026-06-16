# Predictive Maintenance Agent — Agent Behavior & Architecture Spec

> **Companion to `pdm_agent_spec.md`.** That document defines *what the system is and what it
> builds*. This one defines *how the agent behaves and how its competence is engineered* — the
> data-scientist behaviors it must perform, where its competence lives (harness vs. knowledge vs.
> model), how it executes code iteratively, and the mandatory first milestone.
>
> Hand both files to Claude Code together. Where they overlap, the hard constraints in
> `pdm_agent_spec.md` §2 always win.

---

## 1. Core architectural principle

**Competence lives in the scaffolding, not in the model's weights.**

The agent must not rely on the LLM "being smart enough" to do good ML. Instead, competence is
engineered into three layers, each inspectable and improvable without retraining anything:

| Layer | What it holds | Nature | Who owns it |
|---|---|---|---|
| **1. Harness** | Non-negotiable disciplines (leakage checks, time-based validation, output contract, abstention, locked test set) | **Hard guarantee** — code the LLM cannot bypass | ML/platform engineer |
| **2. Knowledge base (`.md`)** | Best-practice playbooks: how to frame, how to validate, what suspicious looks like, asset-specific failure physics | **Soft guidance** — inspectable, editable text the agent retrieves and follows | ML engineer (process) + reliability engineer (domain) |
| **3. LLM (via LiteLLM)** | Contextual reasoning within the rails: tag matching, recommendation phrasing, choosing among templates | **Judgment within rails** | configurable; any provider/model |

The rule: anything that **must always happen** goes in Layer 1 (mechanical). Anything that is
**guidance/judgment** goes in Layer 2 (text) and is executed by Layer 3 (reasoning). Never put a
non-negotiable discipline in Layer 2 or 3, because the LLM will eventually skip it.

---

## 2. Data-scientist behaviors (the agent must perform these)

These encode "act like a good data scientist." Note: a good data scientist's value is mostly
**disciplined skepticism**, not raw technique. The agent reliably performs the disciplined,
rule-governed behaviors below. The deep *contextual* judgment (is this label trustworthy given how
this plant operates?) is supplied by a human at the checkpoints — the agent's job is to **surface
the doubt**, not to resolve it silently.

Required behaviors, each enforced or strongly guided:

1. **Profile before modeling.** Always inspect distributions, missingness, sampling rate, and value
   ranges before any feature engineering or model fitting. Never model blind.
2. **Distrust suspiciously good results.** A near-perfect metric is treated as *evidence of leakage
   until proven otherwise*, not as success. The agent must run the leakage check and report the
   suspicion before reporting the number.
3. **Quantify uncertainty always.** No naked point estimates. Every output carries calibrated
   uncertainty (see output contract in `pdm_agent_spec.md` §5).
4. **Abstain when data is thin.** "Insufficient data to be confident" is a required, expected output.
   The agent must recognize and declare its own data ceiling rather than manufacture a confident
   answer.
5. **Flag, don't assume, about labels.** The agent must not silently trust failure/maintenance labels.
   It flags label quality concerns (possible backfilled timestamps, ambiguous events) and routes them
   to a human checkpoint.
6. **Interpret missing data, never silently fill it.** A gap is ambiguous (sensor dropout vs. machine
   offline vs. unknown) and must be characterized, not imputed away.
7. **Use the right method for the framing, executed correctly.** "Best" = the established best-in-class
   method for the problem type, done without leakage and validated properly — not an exotic model.
8. **Explain its reasoning.** Every non-trivial decision records *why* (which profiling result, which
   knowledge-base playbook, which framing rule drove it) — see provenance, §5.
9. **Stop and commit.** Exploration is bounded (see §4). The agent commits to a final pipeline rather
   than iterating forever.

---

## 3. Knowledge base (`.md`) architecture

The agent consults a **curated, versioned markdown knowledge base** and follows it.

### Structure — separate process from domain
- **`/knowledge/process/`** — *how to do ML correctly*. Relatively universal. Owned by an ML engineer.
  Examples: `framing_selection.md`, `validation_and_splits.md`, `leakage_patterns.md`,
  `uncertainty_quantification.md`, `when_to_abstain.md`, `feature_engineering_principles.md`.
- **`/knowledge/domain/`** — *how specific equipment fails*. Physics-grounded, specific. Owned by a
  reliability/domain engineer. Examples: `rotating_equipment_signatures.md`,
  `bearing_fault_modes.md`, `transformer_dga_thresholds.md`.

Keep them separate: different owners, different maintenance cadence, different generalization.

### Curation is the whole game
- The knowledge base is treated **with the same rigor as code** — reviewed, versioned, signed off.
  A confident LLM following mediocre `.md` produces *confident, consistent mistakes at scale*, which
  is worse than inconsistency. Garbage in the knowledge base is garbage the agent faithfully executes.
- Each playbook must be something a senior engineer would approve. No scraped, generic ML tips.

### Knowledge provenance
- When the agent makes a decision, it records **which `.md` guidance it relied on** (file + version).
- Combined with execution provenance (§5), this makes every wrong result traceable to one of: bad
  data, bad model, or bad guidance — so you fix the specific playbook. Without it, you cannot improve
  the system systematically.

---

## 4. Iterative execution loop

The agent executes code **cell-by-cell**, observes each output, reasons about it, and writes the next
cell accordingly — like a data scientist in a notebook. This adaptiveness is the point: the agent
discovers the data's actual shape instead of guessing it upfront.

### The critical risk this introduces — and the hard rule that contains it
An agent that **reacts to what it sees** can fit the pipeline to the evaluation data by hand, one
informed tweak at a time, producing a fake-excellent final number. Feedback-driven iteration is the
**most common source of data leakage** in real ML. The loop's power is exactly its danger.

**Hard rule (enforced by the harness, not by agent goodwill):**
- The agent iterates **only** on training + a designated validation fold. Explore, observe, engineer,
  react, repeat — freely — within this sandbox.
- The **test/evaluation set is locked away from the loop.** The agent **cannot see test outputs**
  during iteration. The harness runs evaluation on the held-out set **exactly once**, at the end,
  after the pipeline is committed. That single number is the honest one.
- The agent must be **unable to peek** by construction — not merely trusted not to.

### Bounding the loop
- Exploration is **budgeted** (max iterations or an explicit stopping criterion). After the budget,
  the agent commits to a pipeline and locks it. Unbounded iteration yields over-engineered,
  leak-prone, unexplainable pipelines.

### Provenance of the loop
- Capture, per cell: what ran, what it output, what the agent concluded, what it did next. This is the
  audit trail of the agent's reasoning — combined with knowledge provenance (§3), it lets you
  reconstruct *why* the agent built what it built.

### Develop the loop against benchmarks first
- Build and pressure-test the loop by replaying C-MAPSS / CWRU, where the correct answer is known. If
  the loop is leaking, the benchmark number will look suspiciously high — so the benchmark is your
  **leak detector** for the loop itself.

---

## 5. Provenance (ties §2–§4 together)

Every prediction and every build decision carries a trace recording:
- which data window backed it,
- which model + version,
- which `.md` playbook(s) guided the decision,
- the cell-by-cell reasoning of the iterative loop,
- the single locked-test evaluation result.

This is what makes the system **auditable and improvable**: when something is wrong, you can tell
whether it was the data, the model, or the guidance — and fix that specific thing.

---

## 6. Phase 0 — the mandatory thin vertical slice (build this FIRST)

**The biggest risk to this project is not a wrong design — it's building too much before proving the
core works.** The architecture has many justified components; an ambitious architecture's failure
mode is collapsing under its own weight before producing a single trustworthy prediction.

So before any of the breadth (multi-format ingestion, semantic mapping, multi-asset plugins, knowledge
base, full orchestration) is built, build the **thinnest possible end-to-end slice**:

- **One** machine / asset (use a benchmark: C-MAPSS for RUL, or CWRU for fault classification).
- **One** framing (whichever the chosen benchmark supports).
- The **full spine, none of the breadth**: load → shared point-in-time feature layer → one model →
  validation harness with leakage check + locked test set → one prediction object with uncertainty
  and provenance.
- Run it as the **replayed stream** (row-by-row in timestamp order) so the streaming/point-in-time
  path is exercised from day one.

**Exit criterion for Phase 0:** one prediction you trust, with a defensible benchmark number, produced
through the full spine with the leakage guard and locked test set in place.

Only after Phase 0 passes do you build outward (more formats, semantic mapping, the iterative loop,
the knowledge base, more asset types, orchestration). Each addition is then validated against a spine
you already trust. **One trustworthy prediction is worth more than ten components on paper.**

---

## 7. Honest scope reminder (carry from `pdm_agent_spec.md` §2)

This architecture is excellent scaffolding for **extracting the predictive value the data contains and
reporting it honestly**. It does **not** change the data ceiling:

- No failure history → anomaly detection only, never failure prediction.
- "Best" / "top-notch" = best-in-class method, executed without leakage, validated properly, with
  calibrated uncertainty — and **measured**, not asserted. Bestness is a result the validation harness
  *demonstrates*, bounded by the data, not a property you switch on.
- The quality of the *approach* and the performance of the *system* are two different things; the
  second is set by what the data actually contains, which is unknown until real data exists.

The agent behaves like a good data scientist's **discipline made tireless and consistent, plus the
habit of surfacing doubt** — with a human supplying deep contextual judgment at the checkpoints. That
is the most any system can be, and it is a genuinely top-tier thing to build.
