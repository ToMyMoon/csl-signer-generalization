# Status and scope

Protocol v1 signer roles and vocabulary metadata have been frozen in `configs/protocol_v1.yaml` and `protocol_v1/V1/vocabulary.csv`, `protocol_v1/V2/vocabulary.csv`. Participant IDs come from the archive numbering; real identities have not been independently verified.

Train: Participant_01, 02, 03, 04, 05, 09. Val: Participant_10, 08. Test: Participant_07, 06. Four CV validation pairs among non-test participants are (05, 01), (08, 03), (04, 09), (10, 02). Full hash rules and values are in the frozen configuration.

The validated split files are in [V1](protocol_v1/V1/) and [V2](protocol_v1/V2/). Each uses the same unified local landmark features at `data/processed/protocol_v1_features_20261130/`. Each row records a sequence and its signer ID, class ID, gloss, frame count, feature directory, and half-open feature row interval `[row_start, row_stop)`. In `cv_groups.csv`, `validation_fold` gives the fold in which the row is included for validation. Load them with `src.datasets.protocol_sequences.load_split`. The full manifests and batches passed validation. See the [M1 acceptance report](../../docs/handoff/reports/P01b_completion_report.md).

Test images are reserved for automatic processing. During M2–M5, use the validation set for model selection. The one-time M6 evaluation is complete. Use development data for further comparisons.
