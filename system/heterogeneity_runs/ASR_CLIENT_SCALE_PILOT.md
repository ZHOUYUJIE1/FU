# ASR Source client-scale pilot

## Why this pilot exists

The current ASR client-count results are not valid evidence of FU scalability when the Source checkpoint has very low target-client ASR. The `source_only` mode in `system/main.py` trains and evaluates Source, writes the checkpoint and pre-forget ASR evidence, prints the configured Source-ASR gate, and exits before unlearning.

The existing client-count generator independently creates a Dirichlet partition for each value of N. Consequently, target client ID 5 is held fixed, but its actual training examples, test examples, label histogram, and poison-example count are not held fixed across N. This pilot therefore answers a narrow question first: **does a larger training budget allow the target client to learn the backdoor in each independently generated partition?** It does not by itself establish a matched-target-data scalability result.

## Training-budget rule

The existing reference is 10 clients, 100 global rounds, local_epochs=1. For the exploratory scaled-budget arm, use:

| Clients | Global rounds | Rationale |
|---:|---:|---|
| 10 | 100 | Reference |
| 20 | 200 | 2x local data-volume compensation |
| 50 | 500 | 5x local data-volume compensation |
| 100 | 1000 | 10x local data-volume compensation |

Use full participation (`join_ratio=1.0`) so the poisoned target client participates in every round. Keep local epochs, learning rate, batch size, poison rate, trigger, target label, seed, and target-client index unchanged. Do not raise poison rate to force the Source gate to pass.

This is an initial pilot, not an assumed optimal schedule. Inspect the training trajectory and gate output before running FU/Retrain. If the 20-client run is unstable or overfits, stop and inspect before launching 50/100 clients.

## Commands

From the repository root in the `zyj` environment:

```bash
python system/run_asr_source_scale.py --client-counts 20 --seed 321 --alpha 0.1 --rounds-mode scaled --run
```

After checking that Source ASR passes the 80% gate and clean accuracy is reasonable, continue:

```bash
python system/run_asr_source_scale.py --client-counts 50 --seed 321 --alpha 0.1 --rounds-mode scaled --run
python system/run_asr_source_scale.py --client-counts 100 --seed 321 --alpha 0.1 --rounds-mode scaled --run
```

For a 100-round control at 20 clients:

```bash
python system/run_asr_source_scale.py --client-counts 20 --seed 321 --alpha 0.1 --rounds-mode fixed --run
```

For the moderate-heterogeneity alpha=0.3 diagnostic, use a separate dataset/result prefix and the same seed on all three arms:

```bash
python system/run_asr_source_scale.py --client-counts 20 --seed 42 --alpha 0.3 --dataset-prefix ASRmoderateDiag --rounds-mode scaled --run
```

## Outputs and gate

Logs are written under `system/heterogeneity_runs/asr_source_*.log`. The Source checkpoint and JSON config/evaluation artifacts are written under `results/exp_configs/` with the unique `result_tag`. The log must contain `[Source ASR Gate] PASS` before that Source model is eligible for the FU/Retrain comparison. A failed gate is a failed Source training setup, not a FU result.

## Important limitation before paper use

Because the Dirichlet partition is regenerated separately for each N, this pilot does not keep the target client's actual examples fixed. For a definitive client scalability table, a second-stage matched-partition builder is required: preserve the same target-client train/test examples and poison indices, then redistribute only the retained data among N-1 retained clients. Do not describe this pilot as that matched design.
