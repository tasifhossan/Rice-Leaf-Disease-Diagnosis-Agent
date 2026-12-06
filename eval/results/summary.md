# Ablation & Threshold Evaluation Summary

Policy threshold: `ANSWER_THRESHOLD = 0.80` (`decide()` from `tools.py`).

## Rice Classification Metrics

| dataset | total | baseline_accuracy | answered | deferred | coverage | selective_accuracy | deferral_rate | baseline_errors | error_catch_rate | confident_errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test_set | 595 | 0.9765 | 561 | 34 | 0.9429 | 0.9929 | 0.0571 | 14 | 0.7143 | 4 |
| hard_set | 78 | 0.359 | 54 | 24 | 0.6923 | 0.3889 | 0.3077 | 50 | 0.34 | 33 |

## Test Set Per-Class Report
```
precision    recall  f1-score   support

Bacterial Leaf Blight     0.9934    0.9497    0.9711       159
           Brown Spot     0.9814    0.9875    0.9844       160
           Rice Blast     0.9333    0.9722    0.9524       144
 Tungro Virus Disease     1.0000    1.0000    1.0000       132

             accuracy                         0.9765       595
            macro avg     0.9770    0.9774    0.9770       595
         weighted avg     0.9771    0.9765    0.9766       595
```

## Hard Set Per-Class Report
```
precision    recall  f1-score   support

Bacterial Leaf Blight     0.1000    0.0500    0.0667        20
           Brown Spot     1.0000    0.0556    0.1053        18
           Rice Blast     0.3208    0.8500    0.4658        20
 Tungro Virus Disease     0.6429    0.4500    0.5294        20

             accuracy                         0.3590        78
            macro avg     0.5159    0.3514    0.2918        78
         weighted avg     0.5035    0.3590    0.2966        78
```

## Non-Rice (`not_rice`) Rejection Check
- Total images: 19
- Deferred (`clarify` or `reject`): 10/19 (52.6%)
- Wrongly answered (`decision == 'answer'`): 9/19 (47.4%)

Wrongly answered `not_rice` files:
- `eval\hard_set\not_rice\images (1).jpeg` -> Rice Blast (0.8778)
- `eval\hard_set\not_rice\images (14).jpeg` -> Brown Spot (0.9881)
- `eval\hard_set\not_rice\images (16).jpeg` -> Rice Blast (0.8568)
- `eval\hard_set\not_rice\images (17).jpeg` -> Brown Spot (0.8771)
- `eval\hard_set\not_rice\images (18).jpeg` -> Bacterial Leaf Blight (0.9892)
- `eval\hard_set\not_rice\images (4).jpeg` -> Brown Spot (0.9818)
- `eval\hard_set\not_rice\images (5).jpeg` -> Rice Blast (0.8638)
- `eval\hard_set\not_rice\images (6).jpeg` -> Bacterial Leaf Blight (0.9815)
- `eval\hard_set\not_rice\images (8).jpeg` -> Rice Blast (0.8600)
