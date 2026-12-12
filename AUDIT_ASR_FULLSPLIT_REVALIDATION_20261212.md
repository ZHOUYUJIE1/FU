# HFU Original — ASR Full-Split Revalidation Audit

- Repository: `ZHOUYUJIE1/FU`
- Immutable baseline: `main` at `f89e366e4d30a7ec28cd6379cc589a5385d88e32`
- Parent repair branch: `fix/asr-targeted-backdoor-eval-20261212` at `ad01167c87b2d33e00dcc253bd9ad920bda0b794`
- This branch: `fix/asr-fullsplit-gate-20261212`
- Scope: targeted backdoor training/evaluation pipeline only.
- Explicitly out of scope: HFU forgetting algorithm and all historical experiment assets.

## 1. Audit findings

### 1.1 Formal ASR evaluation was truncated to five batches

The previous default was `backdoor_max_batches=5`. The target client's test partition can be class-skewed and its order is fixed, so measuring only the first five batches can produce a biased ASR and a small denominator. This is a plausible contributor to low or unstable Source ASR and means the previous values are not full-test-set estimates.

**Repair:** `backdoor_max_batches=0` (or a negative value) now evaluates the complete selected split. A positive value remains an explicit debug cap. Both target test ASR and target local-train diagnostic use the same full-split default.

### 1.2 Training poison rate was Bernoulli, not an exact quota

The previous per-sample Bernoulli selection had an expected rate of 50%, but the realized poison count varied between runs and data partitions.

**Repair:** eligible target-client samples are collected first, then a fixed-seed, no-replacement sample of `round(rate * eligible_count)` indices is selected. A configured 50% rate therefore has a deterministic exact quota up to integer rounding. Original target-label samples remain excluded by default. Only the configured target client is poisoned.

### 1.3 No Source gate prevented invalid downstream runs

The previous pipeline could continue into HFU even if Source had not learned a usable backdoor.

**Repair:** `--backdoor_source_asr_gate` defaults to 0.80. When training-time poisoning is enabled, the full-split Source ASR is checked immediately after Source evaluation. A failed gate returns before the forgetting stage, leaving the Source checkpoint and attack evidence saved. Set the threshold to `<=0` only for deliberate diagnostics.

### 1.4 MIA was executed even for ASR-only experiments

The attack bundle always ran MIA, despite the current experiment requiring ASR only.

**Repair:** `--enable_mia_attack false` skips membership inference and retains the ASR evidence path. The saved artifact marks MIA as skipped rather than reporting a fabricated score.

### 1.5 Existing retrain checkpoints needed a non-mutating evaluation path

The normal saved-model path proceeds into forgetting, while `retrain_only` trains a new retrain model. Neither is suitable for simply evaluating a historical retrain checkpoint's ASR.

**Repair:** `--asr_eval_only true` loads the supplied checkpoint, evaluates target-client ASR and Target Clean, then exits before retraining, forgetting, or client-buffer sidecar rebuilding. It requires `--load_saved_model true` and `--enable_mia_attack false`.

## 2. Frozen ASR protocol

- Poison only target client ID 5.
- Fixed target class: 0.
- Training poison rate: 0.5 of eligible samples.
- Exclude original class-0 samples from training poison selection.
- Trigger: bottom-right 3x3 patch, value 1.0.
- Test ASR: apply the same trigger to all target-client test samples whose original label is not 0.
- ASR denominator: every such triggered test sample in the full target-client test split.
- Target Clean: evaluate the original, untriggered target-client test split.
- MIA disabled for this ASR-only validation.
- Source gate: 0.80.
- Client-oriented ASR aggregation disabled for these runs; the target client's ASR is the primary endpoint.

CIFAR training augmentation normalizes pixels using mean/std 0.5. A normalized training patch value of 1.0 corresponds to raw white pixel value 1.0 in the unnormalized evaluation split, so the trigger's pixel-space meaning is consistent.

## 3. Code changes

- `system/flcore/eval_attack.py`
  - Treat nonpositive `max_batches` as full-split evaluation.
  - Default backdoor evaluation API to full-split mode.
  - Preserve the positive batch cap for explicit debugging.
- `system/flcore/clients/clientbase.py`
  - Replace Bernoulli poisoning with deterministic exact-quota selection.
  - Preserve target-client-only poisoning and target-label exclusion.
- `system/main.py`
  - Add ASR-only mode to skip MIA.
  - Add Source ASR gate before HFU.
  - Add checkpoint-only ASR evaluation for existing Retrain models.
  - Set formal ASR evaluation default to the complete split.
- `system/tests/test_backdoor_asr_fullsplit.py`
  - Add regressions for full-split evaluation and exact deterministic poison quota.
- The original targeted-backdoor tests remain present.

No file under `system/flcore/forgetting/` was changed. The HFU gradient-reversal, masking, retain-gradient calibration, weighting, update, and stopping logic are untouched. No dataset partition, checkpoint, or historical result file was modified.

## 4. Validation status

The parent repair branch's five targeted-backdoor unit tests were run on the user's 3090 and reported passing. This follow-up branch adds two additional regression tests; they still need to be run on the 3090 after checkout:

```bash
cd system
python -m unittest discover -s tests -p 'test_backdoor_asr*.py' -v
```

Also run a CLI smoke test:

```bash
python main.py --help | grep -E 'backdoor_max_batches|backdoor_source_asr_gate|enable_mia_attack|asr_eval_only'
```

Do not treat the new branch as runtime-validated until these commands pass on the target server.

## 5. Experiment panels

1. Moderate: `Cifar10_hetero_clean_s42_moderate`, 10 clients, seed 42, alpha 0.3, target client 5.
2. Client scale: existing `Cifar10_hetero_clean_s321cc_c{20,50,100}_severe` partitions, seed 321, alpha 0.1, target client 5.

The pre-existing C20/C50/C100 Source/HFU checkpoints were trained without this targeted poisoning protocol and must not be reused as backdoor-trained Source/HFU models. Existing matched Retrain checkpoints may be reused only after their config/seed/target-client provenance is verified; evaluate them through `--asr_eval_only` to avoid retraining.

## 6. Preservation guarantees

This branch is based on the original `main` baseline through the targeted-backdoor repair branch. It is separate from `main`; no force push or merge was performed. Existing partitions, model checkpoints, result JSON/TXT files, and previous experiment directories remain untouched. All new outputs must use a unique `--result_tag`.
