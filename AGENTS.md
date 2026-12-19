# AGENTS.md

## 1. Project Goal

This repository is a computer vision research project on signer-independent isolated sign language recognition.

The current research question is:

Can hand appearance and body-relative semantic location representations improve generalization to unseen signers while reducing signer-specific information?

The project should progress from simple baselines to controlled experiments.

Do not introduce unnecessary model complexity before the baseline and representation experiments are complete.

---

## 2. Research Priorities

The priority order is:

1. Build a reproducible dataset pipeline.
2. Establish a correct baseline.
3. Evaluate signer-independent performance.
4. Implement hand-only representation.
5. Implement normalized body-relative position.
6. Implement semantic body-region representation.
7. Compare the representations under the same training and evaluation settings.
8. Perform error analysis and ablation studies.
9. Only after the above steps, consider more complex model architectures.

Do not skip directly to advanced architectures.

The primary research contribution should come from representation design and controlled evaluation, not simply replacing one backbone with another.

---

## 3. Repository Structure

Follow the existing repository structure.

Important directories:

- `configs/`: experiment configuration files.
- `data/raw/`: original datasets. Never modify files here.
- `data/processed/`: generated or processed data.
- `data/splits/`: train/validation/test split definitions.
- `src/datasets/`: dataset loading and preprocessing logic.
- `src/features/`: hand, pose, body-relative, and semantic-region representations.
- `src/models/`: model definitions.
- `src/training/`: training and evaluation logic.
- `scripts/`: executable entry-point scripts.
- `experiments/`: experiment definitions and summarized results.
- `outputs/`: generated checkpoints, logs, figures, and predictions.
- `notebooks/`: exploratory analysis only.
- `tests/`: automated tests.
- `docs/`: research plans, experimental notes, and design decisions.

Do not create new top-level directories unless clearly necessary.

---

## 4. Data Safety Rules

Never modify or overwrite files inside `data/raw/`.

Do not commit large datasets, videos, model checkpoints, or generated feature files to Git.

Do not commit:

- dataset archives;
- raw videos;
- extracted frames;
- large landmark files;
- model checkpoints;
- API keys;
- passwords;
- tokens;
- `.env` files.

Generated files should normally be placed under `data/processed/` or `outputs/`.

If a script modifies data, it must write a new output file rather than overwriting the original source.

---

## 5. Signer-Independent Evaluation

Signer-independent evaluation is a core requirement of this project.

Training, validation, and test splits must be separated by signer whenever signer IDs are available.

A signer appearing in the test set must not appear in the training set.

Before training, verify that:

`train_signers ∩ val_signers = ∅`

`train_signers ∩ test_signers = ∅`

`val_signers ∩ test_signers = ∅`

If the dataset does not provide signer IDs, report this limitation explicitly rather than silently using random video splits.

Never claim signer-independent performance if the split is not signer-independent.

---

## 6. Representation Experiments

Maintain clear separation between the following representations.

### Baseline

Use the normal input representation defined by the selected baseline.

Do not modify the baseline unless required for compatibility with the dataset.

### Hand-Only Representation

Use hand appearance, hand landmarks, or both.

Do not use full-body appearance unless explicitly required by the experiment.

### Body-Relative Representation

Represent hand position relative to normalized body landmarks rather than absolute image coordinates.

Normalization should reduce differences caused by:

- image resolution;
- camera distance;
- body position;
- body scale;
- shoulder width;
- torso length.

Document the exact normalization formula.

### Semantic Body-Region Representation

Map hand locations into semantic body-relative regions.

Possible regions may include areas such as:

- forehead;
- face;
- chin;
- upper torso;
- central torso;
- left torso;
- right torso;
- neutral signing space.

The exact region definition must be configurable.

Do not hard-code a single region granularity into the entire pipeline.

The implementation should allow experiments using different numbers or definitions of regions.

---

## 7. Experimental Discipline

Change one major experimental variable at a time whenever possible.

For example, when comparing representations:

- use the same train/validation/test split;
- use the same backbone;
- use the same optimizer;
- use the same learning rate schedule;
- use the same number of epochs;
- use the same random seed policy.

This project values controlled comparisons over maximizing one accuracy number.

Every experiment should record:

- configuration;
- random seed;
- dataset split;
- model version;
- representation type;
- training metrics;
- validation metrics;
- test metrics;
- signer-independent metrics;
- runtime information when relevant.

---

## 8. Metrics

At minimum, report:

- Top-1 accuracy;
- Top-5 accuracy when applicable;
- per-class accuracy;
- confusion matrix.

For signer-independent experiments, also analyze performance by signer when possible.

Do not report only overall accuracy.

Pay special attention to confusing sign pairs and classes with similar hand shapes or locations.

---

## 9. Reproducibility

Set random seeds for:

- Python;
- NumPy;
- PyTorch;
- CUDA when applicable.

Configuration values should be stored in YAML configuration files rather than scattered as hard-coded constants.

Training scripts should accept a configuration file.

Example:

`python scripts/train.py --config configs/baseline.yaml`

Evaluation should be runnable separately from training.

Example:

`python scripts/evaluate.py --config configs/baseline.yaml --checkpoint <path>`

---

## 10. Coding Style

Prefer simple, readable implementations.

Avoid unnecessary abstractions.

Do not perform unrelated refactoring.

Do not rewrite working modules unless necessary for the requested task.

Use descriptive names for functions, classes, configuration fields, and experiment outputs.

Add comments for research-specific logic, especially:

- coordinate normalization;
- body-region definitions;
- landmark transformations;
- signer-independent splitting;
- temporal sampling.

Avoid comments that simply repeat obvious Python syntax.

---

## 11. Research Integrity

Do not fabricate experimental results.

Do not create placeholder accuracy numbers and present them as real results.

If an experiment has not been run, mark it clearly as pending.

Do not claim an improvement unless it is supported by actual controlled experiments.

Do not claim novelty based only on code implementation.

Before describing something as a research contribution, check whether it already exists in the literature documented under `docs/literature_notes.md`.

---

## 12. Literature and Design Notes

Important research decisions should be recorded in `docs/`.

Use:

- `docs/literature_notes.md` for relevant papers and previous methods;
- `docs/representation_design.md` for representation definitions and rationale;
- `docs/research_plan.md` for current hypotheses and planned experiments;
- `docs/experiment_log.md` for completed experiments and observations.

Do not store important research reasoning only inside notebooks or chat-generated comments.

---

## 13. Testing Requirements

After modifying dataset or feature-processing code, run the relevant tests.

At minimum verify:

- dataset samples load correctly;
- shapes and data types are correct;
- normalized coordinates remain within expected ranges;
- semantic regions are assigned correctly;
- signer splits do not overlap;
- missing landmarks are handled safely.

When modifying training code, run a small sanity-check experiment before starting full training.

The sanity check should verify that:

- forward pass works;
- loss decreases on a tiny subset;
- gradients are finite;
- checkpoint saving works;
- evaluation code runs.

---

## 14. Before Making Changes

Before editing code:

1. Read `README.md`.
2. Read this `AGENTS.md`.
3. Inspect the relevant existing files.
4. Check existing configuration files.
5. Check `docs/research_plan.md` when the task affects research design.

Do not guess the project structure.

Do not create duplicate implementations if equivalent functionality already exists.

---

## 15. Change Scope

Only modify files necessary for the requested task.

Avoid unrelated formatting changes or refactoring.

If the requested change requires modifying additional files, explain why before doing so when practical.

Do not silently change:

- dataset splits;
- evaluation metrics;
- random seed policies;
- baseline definitions;
- experiment protocols.

These changes can invalidate previous experimental comparisons.

---

## 16. Completion Report

After completing a coding task, report:

1. Files changed.
2. What was implemented.
3. Commands used for verification.
4. Verification results.
5. Any assumptions made.
6. Remaining risks or limitations.
7. Recommended next experiment, if relevant.

If something could not be verified, say so explicitly.

Do not describe unverified behavior as working.

---

## 17. Current Research Stages

The project should currently follow this sequence:

### Stage 0 — Dataset and Sanity Check

Understand the dataset and verify signer-independent splits.

### Stage 1 — Baseline

Reproduce a simple established sign-language recognition baseline.

### Stage 2 — Hand Only

Determine how much information can be recovered from hand information alone.

### Stage 3 — Body Relative

Introduce normalized hand positions relative to the body.

### Stage 4 — Semantic Regions

Replace precise continuous body-relative coordinates with semantic body-region representations.

### Stage 5 — Ablation

Compare:

- hand only;
- absolute coordinates;
- normalized coordinates;
- quantized coordinates;
- semantic regions;
- different region granularities.

### Stage 6 — Error Analysis

Study:

- confusing sign pairs;
- unseen signer failures;
- hand-shape errors;
- location errors;
- temporal-motion errors.

Do not proceed to advanced architectures until Stages 0–4 are working reliably.

---

## 18. Core Research Hypothesis

The current hypothesis is:

A representation that preserves sign-relevant information such as hand shape, motion, orientation, and body-relative semantic location while discarding signer-specific geometric detail may improve generalization to unseen signers.

This is a hypothesis, not an established fact.

All implementation and experiments should be designed to test it rather than assume it is true.
