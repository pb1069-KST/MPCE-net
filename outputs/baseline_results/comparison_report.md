# MPCE-Net vs GBDT Baselines Comparison

## Execution Summary
- **Total Time**: 522.11 seconds
- **Models Tested**: 4/4 successful
- **Parallel Workers**: 4
- **Timestamp**: 2026-02-05 02:19:50

## Performance Rankings

### Best Accuracy
**lightgbm** - 0.9843

### Best F1-Score  
**xgboost** - 0.9111

### Fastest Training
**lightgbm** - 79.20s

### Fastest Inference
**catboost** - 0.0171s

## Detailed Comparison Table

| Model        |   Accuracy |   F1-Macro |   Confidence |   Train Time (s) |   Inference Time (s) |   Throughput (samples/s) |
|:-------------|-----------:|-----------:|-------------:|-----------------:|---------------------:|-------------------------:|
| lightgbm     |     0.9843 |     0.8977 |       0.9867 |            79.2  |               0.2126 |                  46269.8 |
| xgboost      |     0.9837 |     0.9111 |       0.987  |            98.59 |               0.0948 |                 103790   |
| catboost     |     0.9827 |     0.8836 |       0.9792 |           104.17 |               0.0171 |                 576015   |
| sklearn_gbdt |     0.9821 |     0.8837 |       0.9895 |           520.6  |               0.4109 |                  23938.5 |