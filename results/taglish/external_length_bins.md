> **LABEL PROVENANCE:** Labels are AI-generated from opened evidence URLs and exact quotes.
> **RUN STAMPS:** STANDARD

# Taglish results by post length (fixed bins; primary result = all_posts)

| Model | Bin | n | Accuracy | Credible called not credible | Not-credible recall |
|---|---|---|---|---|---|
| roberta-tagalog | all_posts | 152 | 0.2829 | 0.8983 | 0.9118 |
| roberta-tagalog | under_20_words | 15 | 0.4667 | 1.0 | 0.7778 |
| roberta-tagalog | 20_to_39_words | 86 | 0.2907 | 0.8824 | 0.9444 |
| roberta-tagalog | 40_to_99_words | 50 | 0.22 | 0.907 | 1.0 |
| roberta-tagalog | 100_plus_words | 1 | 0.0 | 1.0 | None |
| mbert | all_posts | 152 | 0.2434 | 0.9576 | 0.9412 |
| mbert | under_20_words | 15 | 0.4667 | 1.0 | 0.7778 |
| mbert | 20_to_39_words | 86 | 0.2093 | 1.0 | 1.0 |
| mbert | 40_to_99_words | 50 | 0.24 | 0.8837 | 1.0 |
| mbert | 100_plus_words | 1 | 0.0 | 1.0 | None |
| xlmr | all_posts | 152 | 0.2632 | 0.9407 | 0.9706 |
| xlmr | under_20_words | 15 | 0.6 | 1.0 | 1.0 |
| xlmr | 20_to_39_words | 86 | 0.2326 | 0.9706 | 1.0 |
| xlmr | 40_to_99_words | 50 | 0.22 | 0.8837 | 0.8571 |
| xlmr | 100_plus_words | 1 | 0.0 | 1.0 | None |
