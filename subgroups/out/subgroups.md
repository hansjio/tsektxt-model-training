# Internal Test-Set Subgroup Error Analysis

- **Scope**: Saved predictions on the internal formal-news test set (no retraining, single seed per model).
- **Positive class**: `not_credible` (label 0); `credible` is label 1. Labels follow the publishing source.
- **Uncertainty**: 95% paired bootstrap CIs (1,000 resamples, seed 42). Groups with n < 30 report `n` only.
- **Interpretation**: Results reflect observational associations, not causal effects. Overall RoBERTa-Tagalog vs XLM-R McNemar p = 0.55; do not claim one transformer beats another without statistical test support.

## 1. Join & Overall Accuracy Verification

| Model | Test rows | Pred rows | Joined | Missing/Extra IDs | Label mismatches | Recomputed Acc | `metrics.json` Acc |
|---|---|---|---|---|---|---|---|
| roberta-tagalog | 3803 | 3803 | 3803 | 0/0 | 0 | 0.945043 | 0.945043 |
| mbert | 3803 | 3803 | 3803 | 0/0 | 0 | 0.930055 | 0.930055 |
| xlmr | 3803 | 3803 | 3803 | 0/0 | 0 | 0.942677 | 0.942677 |
| baseline-tfidf | 3803 | 3803 | 3803 | 0/0 | 0 | 0.925848 | 0.925848 |

## 2. Language Subgroups (`tl_ratio`)

| Subgroup | n | Class counts (NC / Cred) | Model | Accuracy [95% CI] | Macro-F1 [95% CI] | F1 (NC) [95% CI] | Recall (NC) [95% CI] |
|---|---|---|---|---|---|---|---|
| none | 0 | — (n < 30; n only) | — | — | — | — | — |
| 0 | 872 | 408 / 464 | roberta-tagalog | 0.952 [0.936, 0.966] | 0.952 [0.935, 0.966] | 0.948 [0.931, 0.964] | 0.939 [0.913, 0.963] |
|  |  |  | mbert | 0.954 [0.938, 0.968] | 0.954 [0.938, 0.968] | 0.950 [0.932, 0.965] | 0.936 [0.910, 0.959] |
|  |  |  | xlmr | 0.961 [0.947, 0.974] | 0.961 [0.947, 0.973] | 0.958 [0.943, 0.972] | 0.951 [0.930, 0.971] |
|  |  |  | baseline-tfidf | 0.954 [0.940, 0.968] | 0.954 [0.940, 0.967] | 0.950 [0.935, 0.965] | 0.941 [0.917, 0.963] |
| (0, 0.5) | 2457 | 719 / 1738 | roberta-tagalog | 0.946 [0.937, 0.955] | 0.936 [0.925, 0.947] | 0.911 [0.895, 0.926] | 0.937 [0.919, 0.956] |
|  |  |  | mbert | 0.938 [0.928, 0.947] | 0.926 [0.915, 0.937] | 0.896 [0.880, 0.912] | 0.919 [0.899, 0.939] |
|  |  |  | xlmr | 0.943 [0.934, 0.952] | 0.932 [0.921, 0.943] | 0.905 [0.888, 0.920] | 0.922 [0.901, 0.941] |
|  |  |  | baseline-tfidf | 0.937 [0.927, 0.947] | 0.924 [0.913, 0.936] | 0.894 [0.876, 0.910] | 0.905 [0.883, 0.926] |
| [0.5, 1] | 474 | 234 / 240 | roberta-tagalog | 0.926 [0.901, 0.949] | 0.926 [0.901, 0.949] | 0.927 [0.900, 0.950] | 0.944 [0.913, 0.971] |
|  |  |  | mbert | 0.846 [0.812, 0.878] | 0.845 [0.811, 0.875] | 0.859 [0.826, 0.890] | 0.953 [0.926, 0.979] |
|  |  |  | xlmr | 0.905 [0.878, 0.930] | 0.905 [0.878, 0.930] | 0.903 [0.873, 0.930] | 0.893 [0.852, 0.932] |
|  |  |  | baseline-tfidf | 0.816 [0.778, 0.850] | 0.813 [0.775, 0.848] | 0.839 [0.802, 0.870] | 0.966 [0.942, 0.987] |

## 3. Candidate-Named Subgroups (`POLITICIANS`)

| Subgroup | n | Class counts (NC / Cred) | Model | Accuracy [95% CI] | Macro-F1 [95% CI] | F1 (NC) [95% CI] | Recall (NC) [95% CI] |
|---|---|---|---|---|---|---|---|
| marcos | 277 | 122 / 155 | roberta-tagalog | 0.953 [0.928, 0.975] | 0.953 [0.925, 0.975] | 0.948 [0.916, 0.975] | 0.967 [0.933, 0.992] |
|  |  |  | mbert | 0.939 [0.910, 0.968] | 0.938 [0.908, 0.967] | 0.932 [0.895, 0.964] | 0.959 [0.919, 0.991] |
|  |  |  | xlmr | 0.942 [0.913, 0.968] | 0.941 [0.912, 0.967] | 0.934 [0.900, 0.963] | 0.934 [0.888, 0.976] |
|  |  |  | baseline-tfidf | 0.942 [0.913, 0.968] | 0.942 [0.913, 0.967] | 0.936 [0.904, 0.964] | 0.959 [0.920, 0.991] |
| robredo | 224 | 131 / 93 | roberta-tagalog | 0.964 [0.942, 0.987] | 0.963 [0.936, 0.986] | 0.970 [0.947, 0.989] | 0.985 [0.959, 1.000] |
|  |  |  | mbert | 0.960 [0.933, 0.982] | 0.959 [0.929, 0.982] | 0.965 [0.940, 0.985] | 0.954 [0.916, 0.985] |
|  |  |  | xlmr | 0.960 [0.933, 0.982] | 0.959 [0.931, 0.982] | 0.966 [0.941, 0.987] | 0.969 [0.934, 0.993] |
|  |  |  | baseline-tfidf | 0.929 [0.893, 0.960] | 0.926 [0.892, 0.959] | 0.940 [0.909, 0.967] | 0.962 [0.927, 0.992] |
| duterte | 1302 | 414 / 888 | roberta-tagalog | 0.931 [0.918, 0.944] | 0.921 [0.906, 0.937] | 0.894 [0.873, 0.916] | 0.913 [0.885, 0.939] |
|  |  |  | mbert | 0.925 [0.911, 0.939] | 0.916 [0.899, 0.931] | 0.887 [0.864, 0.908] | 0.915 [0.889, 0.942] |
|  |  |  | xlmr | 0.943 [0.931, 0.955] | 0.934 [0.919, 0.947] | 0.909 [0.888, 0.929] | 0.896 [0.868, 0.926] |
|  |  |  | baseline-tfidf | 0.924 [0.910, 0.938] | 0.913 [0.897, 0.929] | 0.883 [0.860, 0.904] | 0.899 [0.869, 0.927] |
| pacquiao | 78 | 44 / 34 | roberta-tagalog | 0.962 [0.910, 1.000] | 0.961 [0.910, 1.000] | 0.966 [0.920, 1.000] | 0.977 [0.925, 1.000] |
|  |  |  | mbert | 0.974 [0.936, 1.000] | 0.974 [0.932, 1.000] | 0.978 [0.937, 1.000] | 1.000 [1.000, 1.000] |
|  |  |  | xlmr | 0.923 [0.859, 0.974] | 0.922 [0.857, 0.974] | 0.932 [0.868, 0.978] | 0.932 [0.840, 1.000] |
|  |  |  | baseline-tfidf | 0.923 [0.859, 0.974] | 0.921 [0.855, 0.974] | 0.935 [0.876, 0.980] | 0.977 [0.918, 1.000] |
| moreno | 12 | — (n < 30; n only) | — | — | — | — | — |
| lacson | 89 | 10 / 79 | roberta-tagalog | 0.989 [0.966, 1.000] | 0.973 [0.911, 1.000] | 0.952 [0.842, 1.000] | 1.000 [1.000, 1.000] |
|  |  |  | mbert | 0.978 [0.944, 1.000] | 0.948 [0.855, 1.000] | 0.909 [0.737, 1.000] | 1.000 [1.000, 1.000] |
|  |  |  | xlmr | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
|  |  |  | baseline-tfidf | 0.978 [0.944, 1.000] | 0.948 [0.863, 1.000] | 0.909 [0.750, 1.000] | 1.000 [1.000, 1.000] |
| sotto | 72 | 18 / 54 | roberta-tagalog | 0.931 [0.875, 0.986] | 0.909 [0.819, 0.978] | 0.865 [0.727, 0.966] | 0.889 [0.714, 1.000] |
|  |  |  | mbert | 0.931 [0.861, 0.986] | 0.906 [0.807, 0.979] | 0.857 [0.696, 0.968] | 0.833 [0.643, 1.000] |
|  |  |  | xlmr | 0.944 [0.889, 0.986] | 0.926 [0.839, 0.986] | 0.889 [0.741, 0.984] | 0.889 [0.720, 1.000] |
|  |  |  | baseline-tfidf | 0.958 [0.903, 1.000] | 0.945 [0.873, 1.000] | 0.919 [0.800, 1.000] | 0.944 [0.810, 1.000] |
| pangilinan | 68 | 14 / 54 | roberta-tagalog | 0.941 [0.882, 0.985] | 0.914 [0.812, 0.981] | 0.867 [0.696, 0.971] | 0.929 [0.750, 1.000] |
|  |  |  | mbert | 0.912 [0.838, 0.971] | 0.877 [0.764, 0.961] | 0.812 [0.621, 0.941] | 0.929 [0.750, 1.000] |
|  |  |  | xlmr | 0.956 [0.897, 1.000] | 0.934 [0.847, 1.000] | 0.897 [0.750, 1.000] | 0.929 [0.750, 1.000] |
|  |  |  | baseline-tfidf | 0.971 [0.926, 1.000] | 0.957 [0.882, 1.000] | 0.933 [0.800, 1.000] | 1.000 [1.000, 1.000] |
| any | 1604 | 545 / 1059 | roberta-tagalog | 0.940 [0.928, 0.951] | 0.934 [0.921, 0.945] | 0.914 [0.896, 0.928] | 0.932 [0.911, 0.952] |
|  |  |  | mbert | 0.928 [0.915, 0.940] | 0.921 [0.907, 0.934] | 0.898 [0.878, 0.915] | 0.925 [0.903, 0.946] |
|  |  |  | xlmr | 0.947 [0.936, 0.957] | 0.941 [0.928, 0.952] | 0.921 [0.904, 0.937] | 0.912 [0.888, 0.934] |
|  |  |  | baseline-tfidf | 0.930 [0.917, 0.943] | 0.923 [0.908, 0.937] | 0.899 [0.879, 0.918] | 0.919 [0.896, 0.940] |
| none | 2199 | 816 / 1383 | roberta-tagalog | 0.949 [0.939, 0.957] | 0.945 [0.935, 0.954] | 0.932 [0.918, 0.943] | 0.944 [0.928, 0.958] |
|  |  |  | mbert | 0.931 [0.920, 0.941] | 0.927 [0.916, 0.938] | 0.910 [0.895, 0.923] | 0.934 [0.917, 0.951] |
|  |  |  | xlmr | 0.940 [0.929, 0.949] | 0.936 [0.924, 0.946] | 0.920 [0.906, 0.933] | 0.935 [0.918, 0.951] |
|  |  |  | baseline-tfidf | 0.923 [0.912, 0.933] | 0.918 [0.907, 0.929] | 0.899 [0.884, 0.913] | 0.931 [0.913, 0.948] |

## 4. Length Subgroups (Word-Count Quartiles)

| Subgroup | n | Class counts (NC / Cred) | Model | Accuracy [95% CI] | Macro-F1 [95% CI] | F1 (NC) [95% CI] | Recall (NC) [95% CI] |
|---|---|---|---|---|---|---|---|
| Q1 (14–161w) | 951 | 604 / 347 | roberta-tagalog | 0.933 [0.916, 0.946] | 0.927 [0.909, 0.942] | 0.947 [0.934, 0.959] | 0.954 [0.936, 0.969] |
|  |  |  | mbert | 0.925 [0.910, 0.942] | 0.919 [0.902, 0.937] | 0.941 [0.928, 0.955] | 0.942 [0.922, 0.960] |
|  |  |  | xlmr | 0.930 [0.913, 0.945] | 0.924 [0.905, 0.941] | 0.944 [0.931, 0.957] | 0.940 [0.920, 0.958] |
|  |  |  | baseline-tfidf | 0.918 [0.901, 0.933] | 0.911 [0.891, 0.927] | 0.936 [0.921, 0.949] | 0.949 [0.930, 0.966] |
| Q2 (162–264w) | 957 | 386 / 571 | roberta-tagalog | 0.954 [0.940, 0.967] | 0.952 [0.938, 0.965] | 0.943 [0.925, 0.959] | 0.938 [0.912, 0.960] |
|  |  |  | mbert | 0.921 [0.903, 0.937] | 0.918 [0.899, 0.935] | 0.904 [0.880, 0.923] | 0.922 [0.896, 0.947] |
|  |  |  | xlmr | 0.946 [0.931, 0.960] | 0.943 [0.928, 0.958] | 0.932 [0.913, 0.950] | 0.922 [0.896, 0.948] |
|  |  |  | baseline-tfidf | 0.930 [0.913, 0.947] | 0.928 [0.911, 0.945] | 0.915 [0.894, 0.935] | 0.933 [0.905, 0.958] |
| Q3 (265–467w) | 944 | 175 / 769 | roberta-tagalog | 0.941 [0.926, 0.956] | 0.906 [0.882, 0.927] | 0.849 [0.809, 0.885] | 0.897 [0.849, 0.945] |
|  |  |  | mbert | 0.933 [0.918, 0.949] | 0.896 [0.871, 0.919] | 0.833 [0.791, 0.871] | 0.897 [0.850, 0.941] |
|  |  |  | xlmr | 0.950 [0.936, 0.964] | 0.919 [0.895, 0.941] | 0.868 [0.828, 0.904] | 0.886 [0.836, 0.930] |
|  |  |  | baseline-tfidf | 0.910 [0.891, 0.927] | 0.860 [0.832, 0.885] | 0.776 [0.729, 0.817] | 0.840 [0.785, 0.893] |
| Q4 (468–4719w) | 951 | 196 / 755 | roberta-tagalog | 0.953 [0.940, 0.966] | 0.930 [0.912, 0.950] | 0.891 [0.861, 0.922] | 0.934 [0.898, 0.966] |
|  |  |  | mbert | 0.941 [0.926, 0.955] | 0.915 [0.894, 0.935] | 0.868 [0.835, 0.899] | 0.939 [0.905, 0.971] |
|  |  |  | xlmr | 0.945 [0.932, 0.959] | 0.920 [0.898, 0.940] | 0.874 [0.840, 0.906] | 0.923 [0.885, 0.958] |
|  |  |  | baseline-tfidf | 0.945 [0.931, 0.959] | 0.920 [0.898, 0.940] | 0.874 [0.838, 0.906] | 0.923 [0.885, 0.959] |

## 5. True-Class Subgroups

_Note: `macro_f1` is n/a in single-class subsets; for `credible` (0 not-credible rows), `recall_nc` and `f1_nc` are n/a and accuracy equals credible specificity._

| Subgroup | n | Class counts (NC / Cred) | Model | Accuracy [95% CI] | Macro-F1 [95% CI] | F1 (NC) [95% CI] | Recall (NC) [95% CI] |
|---|---|---|---|---|---|---|---|
| not_credible | 1361 | 1361 / 0 | roberta-tagalog | 0.939 [0.927, 0.952] | n/a | 0.969 [0.962, 0.976] | 0.939 [0.927, 0.952] |
|  |  |  | mbert | 0.930 [0.918, 0.944] | n/a | 0.964 [0.957, 0.971] | 0.930 [0.918, 0.944] |
|  |  |  | xlmr | 0.926 [0.912, 0.940] | n/a | 0.961 [0.954, 0.969] | 0.926 [0.912, 0.940] |
|  |  |  | baseline-tfidf | 0.927 [0.913, 0.941] | n/a | 0.962 [0.954, 0.970] | 0.927 [0.913, 0.941] |
| credible | 2442 | 0 / 2442 | roberta-tagalog | 0.948 [0.940, 0.957] | n/a | n/a | n/a |
|  |  |  | mbert | 0.930 [0.919, 0.940] | n/a | n/a | n/a |
|  |  |  | xlmr | 0.952 [0.943, 0.960] | n/a | n/a | n/a |
|  |  |  | baseline-tfidf | 0.925 [0.915, 0.936] | n/a | n/a | n/a |

## 6. Name-Bias Check (Predicted vs True Not-Credible Share)

| Candidate group | n | True NC share | Model | Pred NC share | Diff (Pred - True) |
|---|---|---|---|---|---|
| marcos | 277 | 0.440 | roberta-tagalog | 0.458 | +0.018 |
|  |  |  | mbert | 0.466 | +0.025 |
|  |  |  | xlmr | 0.440 | +0.000 |
|  |  |  | baseline-tfidf | 0.462 | +0.022 |
| robredo | 224 | 0.585 | roberta-tagalog | 0.603 | +0.018 |
|  |  |  | mbert | 0.571 | -0.013 |
|  |  |  | xlmr | 0.589 | +0.004 |
|  |  |  | baseline-tfidf | 0.612 | +0.027 |
| duterte | 1302 | 0.318 | roberta-tagalog | 0.332 | +0.014 |
|  |  |  | mbert | 0.339 | +0.021 |
|  |  |  | xlmr | 0.309 | -0.009 |
|  |  |  | baseline-tfidf | 0.329 | +0.012 |
| pacquiao | 78 | 0.564 | roberta-tagalog | 0.577 | +0.013 |
|  |  |  | mbert | 0.590 | +0.026 |
|  |  |  | xlmr | 0.564 | +0.000 |
|  |  |  | baseline-tfidf | 0.615 | +0.051 |
| moreno | 12 | — (n < 30; n only) | — | — | — |
| lacson | 89 | 0.112 | roberta-tagalog | 0.124 | +0.011 |
|  |  |  | mbert | 0.135 | +0.022 |
|  |  |  | xlmr | 0.112 | +0.000 |
|  |  |  | baseline-tfidf | 0.135 | +0.022 |
| sotto | 72 | 0.250 | roberta-tagalog | 0.264 | +0.014 |
|  |  |  | mbert | 0.236 | -0.014 |
|  |  |  | xlmr | 0.250 | +0.000 |
|  |  |  | baseline-tfidf | 0.264 | +0.014 |
| pangilinan | 68 | 0.206 | roberta-tagalog | 0.235 | +0.029 |
|  |  |  | mbert | 0.265 | +0.059 |
|  |  |  | xlmr | 0.221 | +0.015 |
|  |  |  | baseline-tfidf | 0.235 | +0.029 |
| any | 1604 | 0.340 | roberta-tagalog | 0.353 | +0.014 |
|  |  |  | mbert | 0.360 | +0.021 |
|  |  |  | xlmr | 0.333 | -0.007 |
|  |  |  | baseline-tfidf | 0.355 | +0.015 |
| none | 2199 | 0.371 | roberta-tagalog | 0.381 | +0.010 |
|  |  |  | mbert | 0.391 | +0.020 |
|  |  |  | xlmr | 0.383 | +0.012 |
|  |  |  | baseline-tfidf | 0.397 | +0.026 |

## 7. Paired McNemar Exact Tests (Subgroups with n >= 100)

_Caution: These are many exploratory subgroup tests (uncorrected two-sided exact binomial p-values); no multiple-comparison claims are made._

| Subgroup type | Subgroup | n | Pair | b (M1 right, M2 wrong) | c (M1 wrong, M2 right) | Exact p-value |
|---|---|---|---|---|---|---|
| language | 0 | 872 | roberta-tagalog vs mbert | 19 | 21 | 0.8746 |
|  |  |  | roberta-tagalog vs xlmr | 14 | 22 | 0.243 |
|  |  |  | roberta-tagalog vs baseline-tfidf | 24 | 26 | 0.8877 |
|  |  |  | mbert vs xlmr | 14 | 20 | 0.3915 |
|  |  |  | mbert vs baseline-tfidf | 20 | 20 | 1 |
|  |  |  | xlmr vs baseline-tfidf | 27 | 21 | 0.4709 |
| language | (0, 0.5) | 2457 | roberta-tagalog vs mbert | 78 | 57 | 0.08481 |
|  |  |  | roberta-tagalog vs xlmr | 57 | 50 | 0.5621 |
|  |  |  | roberta-tagalog vs baseline-tfidf | 87 | 64 | 0.07305 |
|  |  |  | mbert vs xlmr | 53 | 67 | 0.2352 |
|  |  |  | mbert vs baseline-tfidf | 86 | 84 | 0.9389 |
|  |  |  | xlmr vs baseline-tfidf | 84 | 68 | 0.2236 |
| language | [0.5, 1] | 474 | roberta-tagalog vs mbert | 54 | 16 | 5.854e-06 |
|  |  |  | roberta-tagalog vs xlmr | 23 | 13 | 0.1325 |
|  |  |  | roberta-tagalog vs baseline-tfidf | 68 | 16 | 8.542e-09 |
|  |  |  | mbert vs xlmr | 27 | 55 | 0.002642 |
|  |  |  | mbert vs baseline-tfidf | 52 | 38 | 0.1702 |
|  |  |  | xlmr vs baseline-tfidf | 67 | 25 | 1.382e-05 |
| candidate_named | marcos | 277 | roberta-tagalog vs mbert | 8 | 4 | 0.3877 |
|  |  |  | roberta-tagalog vs xlmr | 6 | 3 | 0.5078 |
|  |  |  | roberta-tagalog vs baseline-tfidf | 8 | 5 | 0.5811 |
|  |  |  | mbert vs xlmr | 7 | 8 | 1 |
|  |  |  | mbert vs baseline-tfidf | 9 | 10 | 1 |
|  |  |  | xlmr vs baseline-tfidf | 8 | 8 | 1 |
| candidate_named | robredo | 224 | roberta-tagalog vs mbert | 5 | 4 | 1 |
|  |  |  | roberta-tagalog vs xlmr | 4 | 3 | 1 |
|  |  |  | roberta-tagalog vs baseline-tfidf | 10 | 2 | 0.03857 |
|  |  |  | mbert vs xlmr | 5 | 5 | 1 |
|  |  |  | mbert vs baseline-tfidf | 12 | 5 | 0.1435 |
|  |  |  | xlmr vs baseline-tfidf | 12 | 5 | 0.1435 |
| candidate_named | duterte | 1302 | roberta-tagalog vs mbert | 44 | 37 | 0.5052 |
|  |  |  | roberta-tagalog vs xlmr | 22 | 38 | 0.05189 |
|  |  |  | roberta-tagalog vs baseline-tfidf | 58 | 49 | 0.4394 |
|  |  |  | mbert vs xlmr | 25 | 48 | 0.009542 |
|  |  |  | mbert vs baseline-tfidf | 56 | 54 | 0.9241 |
|  |  |  | xlmr vs baseline-tfidf | 61 | 36 | 0.01439 |
| candidate_named | any | 1604 | roberta-tagalog vs mbert | 57 | 38 | 0.06421 |
|  |  |  | roberta-tagalog vs xlmr | 29 | 40 | 0.2284 |
|  |  |  | roberta-tagalog vs baseline-tfidf | 67 | 51 | 0.1671 |
|  |  |  | mbert vs xlmr | 29 | 59 | 0.001824 |
|  |  |  | mbert vs baseline-tfidf | 64 | 67 | 0.8614 |
|  |  |  | xlmr vs baseline-tfidf | 70 | 43 | 0.01409 |
| candidate_named | none | 2199 | roberta-tagalog vs mbert | 94 | 56 | 0.002406 |
|  |  |  | roberta-tagalog vs xlmr | 65 | 45 | 0.06957 |
|  |  |  | roberta-tagalog vs baseline-tfidf | 112 | 55 | 1.223e-05 |
|  |  |  | mbert vs xlmr | 65 | 83 | 0.1621 |
|  |  |  | mbert vs baseline-tfidf | 94 | 75 | 0.166 |
|  |  |  | xlmr vs baseline-tfidf | 108 | 71 | 0.006961 |
| length | Q1 (14–161w) | 951 | roberta-tagalog vs mbert | 40 | 33 | 0.4828 |
|  |  |  | roberta-tagalog vs xlmr | 32 | 29 | 0.7982 |
|  |  |  | roberta-tagalog vs baseline-tfidf | 53 | 39 | 0.175 |
|  |  |  | mbert vs xlmr | 31 | 35 | 0.7122 |
|  |  |  | mbert vs baseline-tfidf | 43 | 36 | 0.4999 |
|  |  |  | xlmr vs baseline-tfidf | 49 | 38 | 0.2836 |
| length | Q2 (162–264w) | 957 | roberta-tagalog vs mbert | 51 | 19 | 0.000166 |
|  |  |  | roberta-tagalog vs xlmr | 26 | 18 | 0.2912 |
|  |  |  | roberta-tagalog vs baseline-tfidf | 52 | 29 | 0.014 |
|  |  |  | mbert vs xlmr | 26 | 50 | 0.007905 |
|  |  |  | mbert vs baseline-tfidf | 39 | 48 | 0.3912 |
|  |  |  | xlmr vs baseline-tfidf | 51 | 36 | 0.1329 |
| length | Q3 (265–467w) | 944 | roberta-tagalog vs mbert | 32 | 25 | 0.427 |
|  |  |  | roberta-tagalog vs xlmr | 16 | 25 | 0.211 |
|  |  |  | roberta-tagalog vs baseline-tfidf | 48 | 19 | 0.0005216 |
|  |  |  | mbert vs xlmr | 19 | 35 | 0.04022 |
|  |  |  | mbert vs baseline-tfidf | 50 | 28 | 0.01685 |
|  |  |  | xlmr vs baseline-tfidf | 54 | 16 | 5.854e-06 |
| length | Q4 (468–4719w) | 951 | roberta-tagalog vs mbert | 28 | 17 | 0.1352 |
|  |  |  | roberta-tagalog vs xlmr | 20 | 13 | 0.2962 |
|  |  |  | roberta-tagalog vs baseline-tfidf | 26 | 19 | 0.3713 |
|  |  |  | mbert vs xlmr | 18 | 22 | 0.6358 |
|  |  |  | mbert vs baseline-tfidf | 26 | 30 | 0.6889 |
|  |  |  | xlmr vs baseline-tfidf | 24 | 24 | 1 |
| true_class | not_credible | 1361 | roberta-tagalog vs mbert | 51 | 39 | 0.2461 |
|  |  |  | roberta-tagalog vs xlmr | 50 | 32 | 0.05981 |
|  |  |  | roberta-tagalog vs baseline-tfidf | 60 | 43 | 0.1145 |
|  |  |  | mbert vs xlmr | 48 | 42 | 0.5984 |
|  |  |  | mbert vs baseline-tfidf | 60 | 55 | 0.7093 |
|  |  |  | xlmr vs baseline-tfidf | 60 | 61 | 1 |
| true_class | credible | 2442 | roberta-tagalog vs mbert | 100 | 55 | 0.0003756 |
|  |  |  | roberta-tagalog vs xlmr | 44 | 53 | 0.4168 |
|  |  |  | roberta-tagalog vs baseline-tfidf | 119 | 63 | 4.008e-05 |
|  |  |  | mbert vs xlmr | 46 | 100 | 9.237e-06 |
|  |  |  | mbert vs baseline-tfidf | 98 | 87 | 0.4623 |
|  |  |  | xlmr vs baseline-tfidf | 118 | 53 | 7.348e-07 |
