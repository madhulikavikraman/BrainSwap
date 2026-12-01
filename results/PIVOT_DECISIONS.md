# Pivot decisions

Copy new rows into the log in `docs/PIVOTS.md` and add the date.

| Rule | Run(s) | What triggered it | What to do |
| --- | --- | --- | --- |
| P3 | lowdata-20ng/n25 / lowdata-baseline-n25-seed30-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| P3 | lowdata-banking77/n10 / lowdata-hpool-n10-seed27-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| P3 | lowdata-banking77/n10 / lowdata-hmem-n10-seed28-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| P1 | lowdata-banking77/n25 / lowdata-hpool-n25-seed27-p2 | best validation accuracy 0.7513, final 0.7005 | reported with an instability note; no rerun |
| P1 | lowdata-banking77/n25 / lowdata-hpool+hmem-n25-seed28-p2 | best validation accuracy 0.7948, final 0.7130 | reported with an instability note; no rerun |
