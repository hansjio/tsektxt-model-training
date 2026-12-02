> **LABEL PROVENANCE:** Labels are AI-generated from opened evidence URLs and exact quotes.
> **RUN STAMPS:** STANDARD

# Taglish results by post length (fixed bins; primary result = all_posts)

| Model | Bin | n | Accuracy | Credible called not credible | Not-credible recall |
|---|---|---|---|---|---|
| roberta-tagalog | all_posts | 260 | 0.2269 | 0.9037 | 0.9048 |
| roberta-tagalog | under_20_words | 32 | 0.3125 | 0.9524 | 0.8182 |
| roberta-tagalog | 20_to_39_words | 147 | 0.1973 | 0.9141 | 0.9474 |
| roberta-tagalog | 40_to_99_words | 76 | 0.2368 | 0.8769 | 0.9091 |
| roberta-tagalog | 100_plus_words | 5 | 0.4 | 0.75 | 1.0 |
| mbert | all_posts | 260 | 0.1692 | 0.9771 | 0.9286 |
| mbert | under_20_words | 32 | 0.2812 | 1.0 | 0.8182 |
| mbert | 20_to_39_words | 147 | 0.1293 | 1.0 | 1.0 |
| mbert | 40_to_99_words | 76 | 0.1974 | 0.9231 | 0.9091 |
| mbert | 100_plus_words | 5 | 0.2 | 1.0 | 1.0 |
| xlmr | all_posts | 260 | 0.2038 | 0.945 | 0.9762 |
| xlmr | under_20_words | 32 | 0.375 | 0.9524 | 1.0 |
| xlmr | 20_to_39_words | 147 | 0.1565 | 0.9688 | 1.0 |
| xlmr | 40_to_99_words | 76 | 0.2237 | 0.8923 | 0.9091 |
| xlmr | 100_plus_words | 5 | 0.2 | 1.0 | 1.0 |
