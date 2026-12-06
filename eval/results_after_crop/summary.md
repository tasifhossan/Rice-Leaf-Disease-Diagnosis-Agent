# Ablation & Threshold Evaluation Summary

Policy threshold: `ANSWER_THRESHOLD = 0.80` (`decide()` from `tools.py`).

## Rice Classification Metrics

| dataset | total | baseline_accuracy | answered | deferred | coverage | selective_accuracy | deferral_rate | baseline_errors | error_catch_rate | confident_errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test_set | 595 | 0.9731 | 557 | 38 | 0.9361 | 0.9928 | 0.0639 | 16 | 0.75 | 4 |
| hard_set | 78 | 0.3974 | 51 | 27 | 0.6538 | 0.451 | 0.3462 | 47 | 0.4043 | 28 |

## Test Set Per-Class Report
```
precision    recall  f1-score   support

Bacterial Leaf Blight     0.9934    0.9497    0.9711       159
           Brown Spot     0.9814    0.9875    0.9844       160
           Rice Blast     0.9211    0.9722    0.9459       144
 Tungro Virus Disease     1.0000    0.9848    0.9924       132

             accuracy                         0.9731       595
            macro avg     0.9740    0.9736    0.9734       595
         weighted avg     0.9741    0.9731    0.9733       595
```

## Hard Set Per-Class Report
```
precision    recall  f1-score   support

Bacterial Leaf Blight     0.4000    0.1000    0.1600        20
           Brown Spot     0.0000    0.0000    0.0000        18
           Rice Blast     0.3393    0.9500    0.5000        20
 Tungro Virus Disease     0.6667    0.5000    0.5714        20

             accuracy                         0.3974        78
            macro avg     0.3515    0.3875    0.3079        78
         weighted avg     0.3605    0.3974    0.3158        78
```

## Non-Rice (`not_rice`) Rejection Check
- Total images: 19
- Deferred (`clarify` or `reject`): 8/19 (42.1%)
- Wrongly answered (`decision == 'answer'`): 11/19 (57.9%)

Wrongly answered `not_rice` files:
- `eval\hard_set\not_rice\images (10).jpeg` -> Brown Spot (0.9910)
- `eval\hard_set\not_rice\images (11).jpeg` -> Bacterial Leaf Blight (0.9024)
- `eval\hard_set\not_rice\images (12).jpeg` -> Bacterial Leaf Blight (0.8312)
- `eval\hard_set\not_rice\images (14).jpeg` -> Brown Spot (0.9881)
- `eval\hard_set\not_rice\images (17).jpeg` -> Brown Spot (0.9973)
- `eval\hard_set\not_rice\images (18).jpeg` -> Bacterial Leaf Blight (0.9892)
- `eval\hard_set\not_rice\images (4).jpeg` -> Brown Spot (0.9673)
- `eval\hard_set\not_rice\images (5).jpeg` -> Rice Blast (0.8172)
- `eval\hard_set\not_rice\images (6).jpeg` -> Bacterial Leaf Blight (0.8003)
- `eval\hard_set\not_rice\images (8).jpeg` -> Rice Blast (0.9370)
- `eval\hard_set\not_rice\images.jpeg` -> Brown Spot (0.8051)
