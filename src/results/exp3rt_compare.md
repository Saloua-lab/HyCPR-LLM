# EXP3RT vs HyCPR-LLM (Mistral)

## YELP (EXP3RT epoch 3, digit parsed from 1999/2000 generated texts)

| Model | RMSE | MAE | AUC |
|---|---|---|---|
| EXP3RT, generated text | 1.2382 | 0.7725 | 0.6777 |
| EXP3RT, argmax (max_prob_rating) | 1.2377 | 0.7730 | 0.6780 |
| EXP3RT, expected (ours) | 1.1486 | 0.8177 | 0.6965 |
| EXP3RT + DeepFM (w=0.25) | 1.0218 | 0.7999 | 0.7656 |
| CPR-LLM (Mistral) | 1.0131 | 0.7880 | 0.7521 |
| CPR-LLM (Mistral), argmax | 1.1862 | 0.6900 | 0.6138 |
| constant 5 (reference for MAE) | 1.3817 | 0.8330 | 0.5000 |
| HyCPR-LLM (Mistral, DeepFM, w=0.45) | 0.9972 | 0.7900 | 0.7906 |

| Paired difference | RMSE [95%] | MAE [95%] | AUC [95%] |
|---|---|---|---|
| HyCPR-LLM - EXP3RT | -0.1514 [-0.191, -0.113] p=0.0001 | -0.0277 [-0.053, -0.002] p=0.0348 | +0.0941 [+0.060, +0.127] p=0.0005 |
| CPR-LLM - EXP3RT | -0.1354 [-0.179, -0.093] p=0.0001 | -0.0297 [-0.058, -0.001] p=0.0422 | +0.0556 [+0.014, +0.098] p=0.017 |
| EXP3RT+CF - EXP3RT | -0.1267 [-0.157, -0.097] p=0.0001 | -0.0178 [-0.037, +0.002] p=0.081 | +0.0691 [+0.044, +0.094] p=0.0005 |
| HyCPR-LLM - EXP3RT+CF | -0.0246 [-0.038, -0.012] p=0.0001 | -0.0100 [-0.020, -0.000] p=0.0486 | +0.0249 [+0.007, +0.043] p=0.007 |
| HyCPR-LLM - EXP3RT argmax | -0.2406 [-0.281, -0.199] p=0.0001 | +0.0170 [-0.016, +0.051] p=0.333 | +0.1126 [+0.078, +0.146] p=0.0005 |
| CPR-LLM - EXP3RT argmax | -0.2246 [-0.270, -0.179] p=0.0001 | +0.0150 [-0.021, +0.052] p=0.426 | +0.0741 [+0.028, +0.116] p=0.0005 |
| CPR-LLM argmax - EXP3RT argmax | -0.0516 [-0.104, +0.000] p=0.0504 | -0.0830 [-0.121, -0.044] p=0.0001 | -0.0642 [-0.109, -0.019] p=0.006 |

| Conformal (split CP) | width / coverage at 90% | 95% | 99% |
|---|---|---|---|
| EXP3RT | 2.51 / 90.0 | 3.49 / 95.0 | 3.99 / 99.0 |
| EXP3RT + CF | 2.50 / 90.1 | 3.04 / 95.0 | 3.83 / 99.0 |
| HyCPR-LLM | 2.41 / 90.1 | 2.97 / 95.0 | 3.81 / 99.0 |

Cost: 153 generated tokens per prediction on average (median 152); hours per step from the logs: {'teacher': [10.73, 0.59], 'train': [4.95], 'infer': [0.12, 0.12], 'done': [2.04]}

## MovieLens (EXP3RT epoch 2, digit parsed from 2000/2000 generated texts)

| Model | RMSE | MAE | AUC |
|---|---|---|---|
| EXP3RT, generated text | 1.1382 | 0.8075 | 0.6640 |
| EXP3RT, argmax (max_prob_rating) | 1.1373 | 0.8075 | 0.6656 |
| EXP3RT, expected (ours) | 1.1373 | 0.8662 | 0.6900 |
| EXP3RT + UAR-hist (w=0.40) | 0.9731 | 0.7606 | 0.7638 |
| CPR-LLM (Mistral) | 0.8830 | 0.6967 | 0.8256 |
| CPR-LLM (Mistral), argmax | 1.0067 | 0.6925 | 0.7801 |
| constant 5 (reference for MAE) | 1.8799 | 1.5300 | 0.5000 |
| HyCPR-LLM (Mistral, BiasedMF, w=0.85) | 0.8693 | 0.6866 | 0.8336 |

| Paired difference | RMSE [95%] | MAE [95%] | AUC [95%] |
|---|---|---|---|
| HyCPR-LLM - EXP3RT | -0.2680 [-0.299, -0.237] p=0.0001 | -0.1797 [-0.206, -0.153] p=0.0001 | +0.1436 [+0.116, +0.173] p=0.0005 |
| CPR-LLM - EXP3RT | -0.2543 [-0.286, -0.222] p=0.0001 | -0.1696 [-0.197, -0.142] p=0.0001 | +0.1357 [+0.108, +0.165] p=0.0005 |
| EXP3RT+CF - EXP3RT | -0.1642 [-0.188, -0.141] p=0.0001 | -0.1056 [-0.126, -0.085] p=0.0001 | +0.0738 [+0.050, +0.099] p=0.0005 |
| HyCPR-LLM - EXP3RT+CF | -0.1038 [-0.123, -0.085] p=0.0001 | -0.0741 [-0.091, -0.057] p=0.0001 | +0.0698 [+0.052, +0.089] p=0.0005 |
| HyCPR-LLM - EXP3RT argmax | -0.2680 [-0.299, -0.237] p=0.0001 | -0.1209 [-0.150, -0.092] p=0.0001 | +0.1679 [+0.141, +0.195] p=0.0005 |
| CPR-LLM - EXP3RT argmax | -0.2543 [-0.287, -0.222] p=0.0001 | -0.1108 [-0.141, -0.081] p=0.0001 | +0.1600 [+0.132, +0.188] p=0.0005 |
| CPR-LLM argmax - EXP3RT argmax | -0.1306 [-0.171, -0.090] p=0.0001 | -0.1150 [-0.151, -0.078] p=0.0001 | +0.1144 [+0.083, +0.145] p=0.0005 |

| Conformal (split CP) | width / coverage at 90% | 95% | 99% |
|---|---|---|---|
| EXP3RT | 2.95 / 90.1 | 3.34 / 95.0 | 3.90 / 99.0 |
| EXP3RT + CF | 2.81 / 90.1 | 3.21 / 95.1 | 3.81 / 99.0 |
| HyCPR-LLM | 2.61 / 90.1 | 2.95 / 95.0 | 3.67 / 99.0 |

Cost: 152 generated tokens per prediction on average (median 152); hours per step from the logs: {'teacher': [0.62], 'train': [4.56], 'infer': [0.06]}

## AmazonBooks (EXP3RT epoch 1, digit parsed from 2000/2000 generated texts)

| Model | RMSE | MAE | AUC |
|---|---|---|---|
| EXP3RT, generated text | 0.9670 | 0.4960 | 0.6304 |
| EXP3RT, argmax (max_prob_rating) | 0.9651 | 0.4955 | 0.6362 |
| EXP3RT, expected (ours) | 0.8810 | 0.5440 | 0.7070 |
| EXP3RT + DeepFM (w=0.40) | 0.8095 | 0.5525 | 0.7528 |
| CPR-LLM (Mistral) | 0.7799 | 0.5545 | 0.7840 |
| CPR-LLM (Mistral), argmax | 0.9069 | 0.4315 | 0.5936 |
| constant 5 (reference for MAE) | 1.0178 | 0.5060 | 0.5000 |
| HyCPR-LLM (Mistral, MLP, w=0.60) | 0.7707 | 0.5449 | 0.7933 |

| Paired difference | RMSE [95%] | MAE [95%] | AUC [95%] |
|---|---|---|---|
| HyCPR-LLM - EXP3RT | -0.1103 [-0.137, -0.084] p=0.0001 | +0.0009 [-0.016, +0.018] p=0.904 | +0.0863 [+0.043, +0.130] p=0.0005 |
| CPR-LLM - EXP3RT | -0.1011 [-0.131, -0.073] p=0.0001 | +0.0105 [-0.009, +0.029] p=0.269 | +0.0770 [+0.022, +0.129] p=0.004 |
| EXP3RT+CF - EXP3RT | -0.0715 [-0.089, -0.054] p=0.0001 | +0.0085 [-0.003, +0.020] p=0.136 | +0.0458 [+0.015, +0.076] p=0.006 |
| HyCPR-LLM - EXP3RT+CF | -0.0388 [-0.054, -0.025] p=0.0001 | -0.0076 [-0.018, +0.002] p=0.14 | +0.0405 [+0.010, +0.072] p=0.006 |
| HyCPR-LLM - EXP3RT argmax | -0.1945 [-0.224, -0.165] p=0.0001 | +0.0494 [+0.025, +0.074] p=0.0001 | +0.1570 [+0.111, +0.206] p=0.0005 |
| CPR-LLM - EXP3RT argmax | -0.1853 [-0.218, -0.153] p=0.0001 | +0.0590 [+0.033, +0.085] p=0.0001 | +0.1478 [+0.098, +0.199] p=0.0005 |
| CPR-LLM argmax - EXP3RT argmax | -0.0582 [-0.094, -0.023] p=0.0008 | -0.0640 [-0.089, -0.039] p=0.0001 | -0.0427 [-0.101, +0.016] p=0.156 |

| Conformal (split CP) | width / coverage at 90% | 95% | 99% |
|---|---|---|---|
| EXP3RT | 1.68 / 90.0 | 2.37 / 95.0 | 3.80 / 99.0 |
| EXP3RT + CF | 1.65 / 90.0 | 2.27 / 95.0 | 3.57 / 99.0 |
| HyCPR-LLM | 1.62 / 90.0 | 2.14 / 95.0 | 3.51 / 99.0 |

Cost: 164 generated tokens per prediction on average (median 164); hours per step from the logs: {'teacher': [2.16, 2.82, 1.29], 'train': [0.12, 2.52], 'infer': [0.11]}

