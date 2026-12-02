# Pivot rules (pre-registered)

Written on 2026-11-29, before any Phase 2 result exists. These rules decide what happens when a run goes wrong or a result comes out a certain way, so the decision can't be bent to the result. A script (`src/decide_pivot.py`) applies the rules, and stops if a trigger in the YAML block below no longer matches its code. Thresholds are never changed after results exist; if one has to change, the change is logged below with its date and reason, and both versions are reported.

**Ground rule.** Every trigger reads validation numbers or training logs, never test numbers. The only exception is P4, which changes what we *report*, not what we train. No retuning on test, ever.

```yaml
pivots:
  P1_unstable_pooling:
    applies_to: [hpool, hpool+hmem]
    trigger: "final_val_acc < best_val_acc - 0.05"   # last evaluation vs best evaluation (fractions)
    action: >
      Report test numbers of the best checkpoint (as for every variant) plus an instability note
      giving best and final validation accuracy per seed. No rerun, no retuning.

  P2_spiking_fails:
    applies_to: [spiking, analog]
    trigger_any:
      - "best_val_acc <= majority_class_rate + 0.02"   # at chance
      - "any non-finite loss"                           # diverged
      - "pre-clip grad norm > 1e6 on more than 10% of steps"
      - "final train loss >= initial train loss"
    action: >
      Validation-only grid on seed 27: surrogate slope {2, 5, 10} x threshold {0.5, 1.0, 1.5}
      x truncation length {4, 8, 16} (27 runs, short budget = 25% of the task's budget).
      Pick the best by validation accuracy, freeze it, rerun all seeds for BOTH modes
      (spiking and non-spiking twin get the same setting), and report the grid and the choice.

  P3_budget_cap:
    classification:
      trigger: "best checkpoint is at one of the last 2 evaluations before max_steps (1,500)"
      action: >
        Rerun that configuration for all seeds and all variants of the comparison with
        max_steps 3,000. Report both; the original budget stays the headline for Phase 1 continuity.
    generation:
      trigger: "best epoch >= 19 of 20"
      action: "Rerun with max_epochs 30 for every variant in the comparison; report both."
    other_tasks:
      trigger: "best evaluation is the last one before the cap"
      action: "Rerun with the cap raised by 50% for every model in the comparison; report both."

  P4_open_memory_not_better_than_lookup:
    applies_to: [hmem_open]
    trigger: "mean unseen-intent test accuracy of hmem_open <= that of knn, at a given k"
    action: >
      Report it as is. Run the Stage 3 memory ablations (zeroed, label-shuffled, two-intent
      swap) on hmem_open to show whether the trained memory is used at all. No retuning.

  P5_compute_short:
    trigger: "projected compute for the remaining tasks exceeds what is left before the results freeze"
    action: >
      Run in priority order and drop from the end. Required: H1, H2, H5, S1, S2, S5
      (at least 3 per mechanism). Then add H3, H4, S3, S4 in that order. Every drop is logged in
      PLANNED_VS_COMPLETED.md with the reason and the date.

  P6_all_negative:
    trigger: "every task verdict is 'not supported' or 'opposite'"
    action: >
      Report a well-diagnosed negative result: the diagnostics (retrieval analysis, ablations,
      firing rates, slot usage) explain why. This is a valid outcome and is not a reason to add
      mechanisms.

  P7_mixed_hardware:
    trigger: "two runs in one paired comparison have different device or GPU names in run_config.json"
    action: "The comparison is not reported until the odd runs are redone on the shared hardware."

scope_limits:
  allowed_extras_after_stage7_only:
    - "k-winners-take-all sparsity sweep in the feed-forward layer (exploratory)"
    - "one sparse-encoder + memory-of-labeled-examples 2x2 hybrid (exploratory)"
  no_other_new_mechanisms: true
```

## Pivot log (append-only)

| Date | Rule | Run(s) | What triggered it | What was done |
| --- | --- | --- | --- | --- |
| 2026-11-30 | none (setup) | H2 | Open setup details needed fixing before any H2 result | Recorded under Amendments in `PREDICTIONS.md`; no rule changed |
| 2026-11-30 | none (setup) | H2, `hmem_open` | In tests on made-up data, adding up the votes gave 0% on unseen intents because memory holds more seen-intent examples. No H2 result existed | Each intent's vote is now the mean weight of its stored examples (see Amendments in `PREDICTIONS.md`) |
| 2026-11-30 | P3 | lowdata-20ng/n25 / lowdata-baseline-n25-seed30-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | lowdata-banking77/n10 / lowdata-hpool-n10-seed27-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | lowdata-banking77/n10 / lowdata-hmem-n10-seed28-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P1 | lowdata-banking77/n25 / lowdata-hpool-n25-seed27-p2 | best validation accuracy 0.7513, final 0.7005 | reported with an instability note; no rerun |
| 2026-11-30 | P1 | lowdata-banking77/n25 / lowdata-hpool+hmem-n25-seed28-p2 | best validation accuracy 0.7948, final 0.7130 | reported with an instability note; no rerun |
| 2026-11-30 | P3 | gen-20ng/recurrent / gen-spiking-seed27-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | gen-20ng/recurrent / gen-analog-seed27-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | gen-20ng/recurrent / gen-spiking-seed28-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | gen-20ng/recurrent / gen-analog-seed28-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | gen-20ng/recurrent / gen-spiking-seed29-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | lowdata-20ng/n25/recurrent / lowdata-spiking-n25-seed27-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | lowdata-20ng/n25/recurrent / lowdata-spiking-n25-seed29-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | lowdata-banking77/n10/recurrent / lowdata-analog-n10-seed27-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | lowdata-banking77/n10/recurrent / lowdata-spiking-n10-seed28-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | lowdata-banking77/n10/recurrent / lowdata-analog-n10-seed28-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | lowdata-banking77/n10/recurrent / lowdata-spiking-n10-seed29-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | lowdata-banking77/n25/recurrent / lowdata-analog-n25-seed27-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | lowdata-banking77/n25/recurrent / lowdata-spiking-n25-seed28-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | lowdata-banking77/n25/recurrent / lowdata-analog-n25-seed28-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | lowdata-banking77/n25/recurrent / lowdata-spiking-n25-seed29-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | lowdata-banking77/n25/recurrent / lowdata-analog-n25-seed29-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | lowdata-banking77-seen/n25 / lowdata-baseline-n25-seed29-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P1 | lowdata-clinc150/n5 / lowdata-hpool-n5-seed28-p2 | best validation accuracy 0.6040, final 0.4950 | reported with an instability note; no rerun |
| 2026-11-30 | P3 | lowdata-clinc150/n5 / lowdata-baseline_wide-n5-seed29-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P2 | lowdata-imdb/n0/recurrent / lowdata-spiking-n0-seed27-p2 | validation accuracy at chance | validation grid, then rerun both modes |
| 2026-11-30 | P2 | lowdata-imdb/n0/recurrent / lowdata-analog-n0-seed27-p2 | validation accuracy at chance | validation grid, then rerun both modes |
| 2026-11-30 | P2 | lowdata-imdb/n0/recurrent / lowdata-spiking-n0-seed28-p2 | validation accuracy at chance | validation grid, then rerun both modes |
| 2026-11-30 | P2 | lowdata-imdb/n0/recurrent / lowdata-analog-n0-seed28-p2 | validation accuracy at chance | validation grid, then rerun both modes |
| 2026-11-30 | P2 | lowdata-imdb/n0/recurrent / lowdata-spiking-n0-seed29-p2 | validation accuracy at chance | validation grid, then rerun both modes |
| 2026-11-30 | P3 | lowdata-imdb/n0/recurrent / lowdata-analog-n0-seed29-p2 | best result came at the training limit | P2 comes first; P3 then checks the runs that use its chosen setting |
| 2026-11-30 | P3 | lowdata-sst2/n0/recurrent / lowdata-spiking-n0-seed27-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | lowdata-sst2/n0/recurrent / lowdata-analog-n0-seed27-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | lowdata-sst2/n0/recurrent / lowdata-spiking-n0-seed29-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P4 | H2, 5 new examples per intent | hmem_open 0.2657 <= knn 0.3025 | reported as is, with the memory changes |
| 2026-11-30 | P4 | H2, 10 new examples per intent | hmem_open 0.3170 <= knn 0.4259 | reported as is, with the memory changes |
| 2026-12-01 | P2 | lowdata-imdb/n0/recurrent | grid finished | chosen setting: {'slope': 2, 'theta': 1.0, 'truncation': 16} |
| 2026-12-01 | P3 | lowdata-imdb/n0/recurrent / lowdata-spiking-n0-seed27-p2tuned | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-12-01 | P3 | recall / recall-bank64-seed27-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-12-01 | P3 | recall / recall-attn-seed28-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-12-01 | P3 | recall / recall-bank64-seed28-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-12-01 | P3 | recall / recall-bank64+steps2-seed28-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-12-01 | P3 | recall / recall-bank64-seed29-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-12-01 | P3 | recall / recall-bank64+steps2-seed29-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-12-01 | none (Stage 8 choice) | `kwta25` | Mean validation accuracy at 10 per class: kwta50 67.25%, kwta25 67.12%, kwta10 66.53%, kwta05 65.49%. Tied within 0.5 points: kwta50, kwta25 | Chose the smallest tied share, kwta25, before training kwta25+hmem (exploratory; `results/stage8/kwta-choice.json`) |
| 2026-12-01 | P1 | hybrid-banking77/n10 / lowdata-kwta25-n10-seed27-p2 | best validation accuracy 0.6839, final 0.6301 | reported with an instability note; no rerun |
| 2026-12-01 | P3 | hybrid-banking77/n10 / lowdata-hmem-n10-seed28-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-12-01 | P1 | kwta-banking77/n10 / lowdata-kwta25-n10-seed27-p2 | best validation accuracy 0.6839, final 0.6301 | reported with an instability note; no rerun |
| 2026-12-01 | P1 | kwta-banking77/n10 / lowdata-kwta05-n10-seed27-p2 | best validation accuracy 0.6663, final 0.5938 | reported with an instability note; no rerun |
| 2026-12-01 | P1 | kwta-banking77/n10 / lowdata-kwta05-n10-seed28-p2 | best validation accuracy 0.6591, final 0.5896 | reported with an instability note; no rerun |
| 2026-12-01 | P1 | hybrid-banking77/n10 / lowdata-kwta25+hmem-n10-seed28-p2 | best validation accuracy 0.6777, final 0.6249 | reported with an instability note; no rerun |
| 2026-12-01 | P1 | kwta-banking77/n25 / lowdata-kwta50-n25-seed29-p2 | best validation accuracy 0.7845, final 0.7326 | reported with an instability note; no rerun |
| 2026-12-01 | P1 | kwta-banking77/n25 / lowdata-kwta10-n25-seed28-p2 | best validation accuracy 0.7855, final 0.6995 | reported with an instability note; no rerun |
| 2026-12-01 | P1 | kwta-banking77/n25 / lowdata-kwta05-n25-seed28-p2 | best validation accuracy 0.7772, final 0.7098 | reported with an instability note; no rerun |
| 2026-12-01 | P3 | kwta-banking77/n25 / lowdata-kwta10-n25-seed27-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
