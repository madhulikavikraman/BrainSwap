# Pivot decisions

Copy new rows into the log in `docs/PIVOTS.md` and add the date.

| Rule | Run(s) | What triggered it | What to do |
| --- | --- | --- | --- |
| P3 | gen-20ng/recurrent / gen-spiking-seed27-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| P3 | gen-20ng/recurrent / gen-analog-seed27-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| P3 | gen-20ng/recurrent / gen-spiking-seed28-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| P3 | gen-20ng/recurrent / gen-analog-seed28-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| P3 | gen-20ng/recurrent / gen-spiking-seed29-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| P3 | lowdata-20ng/n25 / lowdata-baseline-n25-seed30-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| P3 | lowdata-20ng/n25/recurrent / lowdata-spiking-n25-seed27-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| P3 | lowdata-20ng/n25/recurrent / lowdata-spiking-n25-seed29-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| P3 | lowdata-banking77-seen/n25 / lowdata-baseline-n25-seed29-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| P3 | lowdata-banking77/n10 / lowdata-hpool-n10-seed27-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| P3 | lowdata-banking77/n10 / lowdata-hmem-n10-seed28-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| P3 | lowdata-banking77/n10/recurrent / lowdata-analog-n10-seed27-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| P3 | lowdata-banking77/n10/recurrent / lowdata-spiking-n10-seed28-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| P3 | lowdata-banking77/n10/recurrent / lowdata-analog-n10-seed28-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| P3 | lowdata-banking77/n10/recurrent / lowdata-spiking-n10-seed29-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| P1 | lowdata-banking77/n25 / lowdata-hpool-n25-seed27-p2 | best validation accuracy 0.7513, final 0.7005 | reported with an instability note; no rerun |
| P1 | lowdata-banking77/n25 / lowdata-hpool+hmem-n25-seed28-p2 | best validation accuracy 0.7948, final 0.7130 | reported with an instability note; no rerun |
| P3 | lowdata-banking77/n25/recurrent / lowdata-analog-n25-seed27-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| P3 | lowdata-banking77/n25/recurrent / lowdata-spiking-n25-seed28-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| P3 | lowdata-banking77/n25/recurrent / lowdata-analog-n25-seed28-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| P3 | lowdata-banking77/n25/recurrent / lowdata-spiking-n25-seed29-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| P3 | lowdata-banking77/n25/recurrent / lowdata-analog-n25-seed29-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| P1 | lowdata-clinc150/n5 / lowdata-hpool-n5-seed28-p2 | best validation accuracy 0.6040, final 0.4950 | reported with an instability note; no rerun |
| P3 | lowdata-clinc150/n5 / lowdata-baseline_wide-n5-seed29-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| P2 | lowdata-imdb/n0/recurrent / lowdata-spiking-n0-seed27-p2 | validation accuracy at chance | validation grid, then rerun both modes |
| P2 | lowdata-imdb/n0/recurrent / lowdata-analog-n0-seed27-p2 | validation accuracy at chance | validation grid, then rerun both modes |
| P2 | lowdata-imdb/n0/recurrent / lowdata-spiking-n0-seed28-p2 | validation accuracy at chance | validation grid, then rerun both modes |
| P2 | lowdata-imdb/n0/recurrent / lowdata-analog-n0-seed28-p2 | validation accuracy at chance | validation grid, then rerun both modes |
| P2 | lowdata-imdb/n0/recurrent / lowdata-spiking-n0-seed29-p2 | validation accuracy at chance | validation grid, then rerun both modes |
| P3 | lowdata-imdb/n0/recurrent / lowdata-analog-n0-seed29-p2 | best result came at the training limit | P2 comes first; P3 then checks the runs that use its chosen setting |
| P3 | lowdata-imdb/n0/recurrent / lowdata-spiking-n0-seed27-p2tuned | best result came at the training limit | rerun the whole comparison with a higher limit |
| P3 | lowdata-sst2/n0/recurrent / lowdata-spiking-n0-seed27-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| P3 | lowdata-sst2/n0/recurrent / lowdata-analog-n0-seed27-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| P3 | lowdata-sst2/n0/recurrent / lowdata-spiking-n0-seed29-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| P3 | recall / recall-bank64-seed27-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| P3 | recall / recall-attn-seed28-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| P3 | recall / recall-bank64-seed28-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| P3 | recall / recall-bank64+steps2-seed28-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| P3 | recall / recall-bank64-seed29-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| P3 | recall / recall-bank64+steps2-seed29-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| P4 | H2, 5 new examples per intent | hmem_open 0.2657 <= knn 0.3025 | reported as is, with the memory changes |
| P4 | H2, 10 new examples per intent | hmem_open 0.3170 <= knn 0.4259 | reported as is, with the memory changes |
| P2 | lowdata-imdb/n0/recurrent | grid finished | chosen setting: {'slope': 2, 'theta': 1.0, 'truncation': 16} |
