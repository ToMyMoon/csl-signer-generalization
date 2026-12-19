# 00_sanity_check

Status: development overfit pipeline check passed on 2026-11-30. Formal nonempty signer-disjoint evaluation is still pending.

Verify data provenance, signer-disjoint splits, sample loading, shapes, missing landmarks, then a tiny training run with decreasing loss, finite gradients, checkpoint saving and independent evaluation.

Executed configuration: `configs/gru_overfit_sanity_20261130.yaml`. A single-layer GRU fitted 6 classes / 18 complete development sequences / 302 frames with explicit point and time masks. Cross-entropy decreased from 1.807508 to 0.000240 in 500 fixed full-batch steps. All 18 fitting samples were classified correctly. Gradients were finite; checkpoint reload, optimizer resume from step 250, and separate-process evaluation reproduced the same outputs exactly. All 54 tests passed.

Evaluation uses exactly the fitting samples (resubstitution), not heldout signers. Validation and test roles are empty; no formal split or baseline was created. Source data, previous features and frozen historical configurations were preserved. See `docs/gru_overfit_sanity_20261130.md` for full metrics, assumptions, implementation changes, checkpoints and reproducible commands.

Store experiment definitions, configuration references and actual result summaries here. Store checkpoints and generated outputs under outputs/. Record completed runs in docs/experiment_log.md.
