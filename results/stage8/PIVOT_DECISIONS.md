# Pivot decisions

Copy new rows into the log in `docs/PIVOTS.md` and add the date.

| Rule | Run(s) | What triggered it | What to do |
| --- | --- | --- | --- |
| P1 | hybrid-banking77/n10 / lowdata-kwta25-n10-seed27-p2 | best validation accuracy 0.6839, final 0.6301 | reported with an instability note; no rerun |
| P1 | hybrid-banking77/n10 / lowdata-kwta25+hmem-n10-seed28-p2 | best validation accuracy 0.6777, final 0.6249 | reported with an instability note; no rerun |
| P3 | hybrid-banking77/n10 / lowdata-hmem-n10-seed28-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| P1 | kwta-banking77/n10 / lowdata-kwta25-n10-seed27-p2 | best validation accuracy 0.6839, final 0.6301 | reported with an instability note; no rerun |
| P1 | kwta-banking77/n10 / lowdata-kwta05-n10-seed27-p2 | best validation accuracy 0.6663, final 0.5938 | reported with an instability note; no rerun |
| P1 | kwta-banking77/n10 / lowdata-kwta05-n10-seed28-p2 | best validation accuracy 0.6591, final 0.5896 | reported with an instability note; no rerun |
| P1 | kwta-banking77/n25 / lowdata-kwta50-n25-seed29-p2 | best validation accuracy 0.7845, final 0.7326 | reported with an instability note; no rerun |
| P1 | kwta-banking77/n25 / lowdata-kwta10-n25-seed28-p2 | best validation accuracy 0.7855, final 0.6995 | reported with an instability note; no rerun |
| P1 | kwta-banking77/n25 / lowdata-kwta05-n25-seed28-p2 | best validation accuracy 0.7772, final 0.7098 | reported with an instability note; no rerun |
| P3 | kwta-banking77/n25 / lowdata-kwta10-n25-seed27-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
