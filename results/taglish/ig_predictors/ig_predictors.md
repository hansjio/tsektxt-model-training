# Taglish Integrated Gradients Top Predictors (Chapter III, G.1–G.4)

- **Dataset**: `taglish_final/taglish_test.csv` (`n=152`: `34` not credible, `118` credible; labels are AI-generated from opened evidence URLs and exact quotes).
- **Settings**: `max_length=128`, padding-token baseline, target `logit(not_credible) - logit(credible)`, adaptive steps `100..800`, 5% completeness tolerance, single seed (`42`), bootstrap `1,000` resamples (`seed=42`), `min_df=3`.
- **Caveats**: Attributions show what each single-seed frozen model relies on, not ground truth. Main tables drop `@mentions`, URLs, and punctuation-only tokens (no letter or digit); unfiltered lists including punctuation are kept in `ig_predictors.json`.

## 1. Deviations / Points Not Followed Exactly from G.1–G.4

- Supplementary test set size is n=152 rather than the 300-500 posts stated in Chapter III, and labels are AI-generated from opened evidence URLs and exact quotes rather than two human annotators.
- Platform coverage in taglish_test.csv is X (113) and Facebook (39) only; zero Reddit posts are present.
- Because all three models predicted most posts as not credible (137, 145, and 144 of 152), the predicted-credible contrast groups are small (15, 7, and 8 posts), so few or zero words meet the df >= 3 threshold in the contrast groups.
- Category taxonomy adds a sixth category ('function words and other') beyond the five categories named in G.1/G.2 because English and Tagalog function words and general lexical items frequently appear among top IG words.
- Main tables filter out punctuation-only tokens (tokens with no letter or digit); unfiltered lists including punctuation are retained in ig_predictors.json.
- G.1 also specifies applying IG to a stratified sample of 300 internal test articles as a method check; those internal results are already stored separately in results/ig_internal/ and are not re-run in this Taglish-only analysis.
- G.3/G.4 entity, issue, and claim-type tag comparisons are limited: taglish_test.csv omits C.3 tag columns (0/152), and annotation_tab_import.csv has partial coverage (issue_category 46/152, claim_type 46/152, candidate_political_actor 50/152), so candidate concentration in issue categories is not assessed.

## 2. Prediction Counts (Decision 11 Check) & Completeness

| Model | n | Pred NC (FP+TP) | Expected FP+TP | Match | Pred Cr | Converged (<=5%) | Unconverged | Mean Rel Err | Median Rel Err | Max Rel Err | Mean Steps | Max Steps | Truncated |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RoBERTa-Tagalog | 152 | 137 | 137 | True | 15 | 152/152 (100.0%) | 0 | 0.0061 | 0.0028 | 0.0432 | 103.3 | 200 | 3 |
| mBERT | 152 | 145 | 145 | True | 7 | 152/152 (100.0%) | 0 | 0.0005 | 0.0001 | 0.0132 | 100.0 | 100 | 5 |
| XLM-RoBERTa | 152 | 144 | 144 | True | 8 | 149/152 (98.0%) | 3 | 0.0205 | 0.0168 | 0.3218 | 168.4 | 800 | 4 |

## 3. Primary Top-20 Lists (Predicted Not Credible, Toward Not Credible, df >= 3)

### RoBERTa-Tagalog (n_posts=137, qualifying=176, dropped @mention/URL=50, dropped non-alnum df>=3=6)

| Rank | Word | Summed Attr | Mean Attr | Doc Freq | Bootstrap Top-20 Share | Category |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 1 | `ang` | 6.6508 | 0.0747 | 89 | 1.000 (1000/1000) | function words and other |
| 2 | `na` | 4.4692 | 0.0508 | 88 | 1.000 (1000/1000) | function words and other |
| 3 | `ng` | 3.6294 | 0.0412 | 88 | 1.000 (1000/1000) | function words and other |
| 4 | `mga` | 3.4388 | 0.0661 | 52 | 1.000 (1000/1000) | function words and other |
| 5 | `leni` | 1.5100 | 0.0431 | 35 | 1.000 (1000/1000) | political names and entities |
| 6 | `at` | 1.3480 | 0.0236 | 57 | 0.999 (999/1000) | function words and other |
| 7 | `ay` | 1.1285 | 0.0537 | 21 | 0.987 (987/1000) | function words and other |
| 8 | `look` | 1.1068 | 0.2214 | 5 | 0.834 (834/1000) | function words and other |
| 9 | `halalan2022` | 1.0098 | 0.1010 | 10 | 0.835 (835/1000) | hashtags and meme phrases |
| 10 | `robredo` | 0.9760 | 0.0279 | 35 | 0.907 (907/1000) | political names and entities |
| 11 | `voteph` | 0.7923 | 0.1585 | 5 | 0.694 (694/1000) | hashtags and meme phrases |
| 12 | `hindi` | 0.7806 | 0.0237 | 33 | 0.859 (859/1000) | function words and other |
| 13 | `yung` | 0.7806 | 0.0434 | 18 | 0.717 (717/1000) | function words and other |
| 14 | `eleksyon2022` | 0.7335 | 0.1048 | 7 | 0.687 (687/1000) | hashtags and meme phrases |
| 15 | `presidential` | 0.6976 | 0.0249 | 28 | 0.738 (738/1000) | political names and entities |
| 16 | `phvote` | 0.6844 | 0.1711 | 4 | 0.565 (565/1000) | hashtags and meme phrases |
| 17 | `ito` | 0.6682 | 0.0371 | 18 | 0.614 (614/1000) | function words and other |
| 18 | `debate` | 0.5179 | 0.0432 | 12 | 0.328 (328/1000) | election-related terms |
| 19 | `yan` | 0.4925 | 0.0616 | 8 | 0.301 (301/1000) | function words and other |
| 20 | `is` | 0.4892 | 0.0376 | 13 | 0.322 (322/1000) | function words and other |

### mBERT (n_posts=145, qualifying=225, dropped @mention/URL=60, dropped non-alnum df>=3=6)

| Rank | Word | Summed Attr | Mean Attr | Doc Freq | Bootstrap Top-20 Share | Category |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 1 | `ng` | 4.7086 | 0.0485 | 97 | 1.000 (1000/1000) | function words and other |
| 2 | `leni` | 2.9374 | 0.0839 | 35 | 1.000 (1000/1000) | political names and entities |
| 3 | `ang` | 2.6778 | 0.0273 | 98 | 1.000 (1000/1000) | function words and other |
| 4 | `sa` | 2.3560 | 0.0251 | 94 | 1.000 (1000/1000) | function words and other |
| 5 | `na` | 1.8737 | 0.0199 | 94 | 1.000 (1000/1000) | function words and other |
| 6 | `eleksyon` | 1.7390 | 0.0621 | 28 | 0.971 (971/1000) | election-related terms |
| 7 | `mga` | 1.3566 | 0.0234 | 58 | 0.998 (998/1000) | function words and other |
| 8 | `marcos` | 1.2324 | 0.0474 | 26 | 0.981 (981/1000) | political names and entities |
| 9 | `ay` | 1.0314 | 0.0469 | 22 | 0.935 (935/1000) | function words and other |
| 10 | `robredo` | 0.8463 | 0.0242 | 35 | 0.719 (719/1000) | political names and entities |
| 11 | `comelec` | 0.7907 | 0.0240 | 33 | 0.615 (615/1000) | political names and entities |
| 12 | `voteph` | 0.7757 | 0.1551 | 5 | 0.610 (610/1000) | hashtags and meme phrases |
| 13 | `presidential` | 0.6927 | 0.0247 | 28 | 0.545 (545/1000) | political names and entities |
| 14 | `pilipinasdebates2022` | 0.6540 | 0.1635 | 4 | 0.446 (446/1000) | hashtags and meme phrases |
| 15 | `look` | 0.6467 | 0.1293 | 5 | 0.459 (459/1000) | function words and other |
| 16 | `the` | 0.6219 | 0.0249 | 25 | 0.411 (411/1000) | function words and other |
| 17 | `nga` | 0.6066 | 0.1011 | 6 | 0.388 (388/1000) | function words and other |
| 18 | `ourvoteourfuture` | 0.5972 | 0.1493 | 4 | 0.366 (366/1000) | hashtags and meme phrases |
| 19 | `at` | 0.5955 | 0.0096 | 62 | 0.410 (410/1000) | function words and other |
| 20 | `debate` | 0.5848 | 0.0487 | 12 | 0.346 (346/1000) | election-related terms |

### XLM-RoBERTa (n_posts=144, qualifying=204, dropped @mention/URL=60, dropped non-alnum df>=3=6)

| Rank | Word | Summed Attr | Mean Attr | Doc Freq | Bootstrap Top-20 Share | Category |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 1 | `at` | 1.3677 | 0.0228 | 60 | 1.000 (1000/1000) | function words and other |
| 2 | `robredo` | 1.2654 | 0.0383 | 33 | 0.976 (976/1000) | political names and entities |
| 3 | `eleksyon` | 1.1232 | 0.0416 | 27 | 0.997 (997/1000) | election-related terms |
| 4 | `na` | 1.0220 | 0.0111 | 92 | 0.945 (945/1000) | function words and other |
| 5 | `marcos` | 0.8224 | 0.0316 | 26 | 0.959 (959/1000) | political names and entities |
| 6 | `hindi` | 0.6427 | 0.0184 | 35 | 0.851 (851/1000) | function words and other |
| 7 | `jr` | 0.5526 | 0.0461 | 12 | 0.553 (553/1000) | political names and entities |
| 8 | `of` | 0.5423 | 0.0226 | 24 | 0.655 (655/1000) | function words and other |
| 9 | `ay` | 0.4957 | 0.0236 | 21 | 0.603 (603/1000) | function words and other |
| 10 | `to` | 0.4827 | 0.0230 | 21 | 0.551 (551/1000) | function words and other |
| 11 | `a` | 0.4607 | 0.0256 | 18 | 0.519 (519/1000) | function words and other |
| 12 | `sa` | 0.4468 | 0.0050 | 90 | 0.505 (505/1000) | function words and other |
| 13 | `kay` | 0.4051 | 0.0368 | 11 | 0.407 (407/1000) | function words and other |
| 14 | `mga` | 0.4026 | 0.0073 | 55 | 0.415 (415/1000) | function words and other |
| 15 | `kung` | 0.3956 | 0.0220 | 18 | 0.321 (321/1000) | function words and other |
| 16 | `candidate` | 0.3692 | 0.0264 | 14 | 0.278 (278/1000) | election-related terms |
| 17 | `i` | 0.3493 | 0.0437 | 8 | 0.262 (262/1000) | function words and other |
| 18 | `itong` | 0.3470 | 0.0868 | 4 | 0.268 (268/1000) | function words and other |
| 19 | `audit` | 0.3410 | 0.0852 | 4 | 0.276 (276/1000) | function words and other |
| 20 | `ito` | 0.3182 | 0.0177 | 18 | 0.206 (206/1000) | function words and other |

## 4. Opposite Direction on Predicted Not Credible (Toward Credible, df >= 3)

### RoBERTa-Tagalog (n_posts=137, qualifying=92)

| Rank | Word | Summed Attr | Mean Attr | Doc Freq | Category |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | `po` | -0.8373 | -0.0761 | 11 | function words and other |
| 2 | `para` | -0.6556 | -0.0219 | 30 | function words and other |
| 3 | `on` | -0.4190 | -0.0299 | 14 | function words and other |
| 4 | `kay` | -0.3289 | -0.0299 | 11 | function words and other |
| 5 | `said` | -0.3114 | -0.0778 | 4 | function words and other |
| 6 | `comelec` | -0.2894 | -0.0100 | 29 | political names and entities |
| 7 | `for` | -0.2371 | -0.0125 | 19 | function words and other |
| 8 | `of` | -0.2167 | -0.0090 | 24 | function words and other |
| 9 | `bongbong` | -0.1996 | -0.0200 | 10 | political names and entities |
| 10 | `over` | -0.1855 | -0.0618 | 3 | function words and other |
| 11 | `city` | -0.1828 | -0.0457 | 4 | function words and other |
| 12 | `araw` | -0.1758 | -0.0293 | 6 | Taglish expressions and slang |
| 13 | `kahit` | -0.1716 | -0.0343 | 5 | function words and other |
| 14 | `election` | -0.1652 | -0.0275 | 6 | election-related terms |
| 15 | `hanggang` | -0.1513 | -0.0216 | 7 | function words and other |
| 16 | `ferdinand` | -0.1440 | -0.0288 | 5 | political names and entities |
| 17 | `campaign` | -0.1417 | -0.0283 | 5 | election-related terms |
| 18 | `naman` | -0.1391 | -0.0155 | 9 | function words and other |
| 19 | `kaniyang` | -0.1297 | -0.0324 | 4 | function words and other |
| 20 | `the` | -0.1271 | -0.0045 | 28 | function words and other |

### mBERT (n_posts=145, qualifying=57)

| Rank | Word | Summed Attr | Mean Attr | Doc Freq | Category |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | `jr` | -0.3523 | -0.0320 | 11 | political names and entities |
| 2 | `2022` | -0.2970 | -0.0297 | 10 | election-related terms |
| 3 | `para` | -0.2753 | -0.0086 | 32 | function words and other |
| 4 | `feb` | -0.2741 | -0.0914 | 3 | function words and other |
| 5 | `said` | -0.2490 | -0.0830 | 3 | function words and other |
| 6 | `audit` | -0.1884 | -0.0471 | 4 | function words and other |
| 7 | `duterte` | -0.1620 | -0.0405 | 4 | political names and entities |
| 8 | `senador` | -0.1615 | -0.0538 | 3 | political names and entities |
| 9 | `desisyon2022` | -0.1527 | -0.0153 | 10 | hashtags and meme phrases |
| 10 | `commission` | -0.1515 | -0.0253 | 6 | function words and other |
| 11 | `araw` | -0.1486 | -0.0248 | 6 | Taglish expressions and slang |
| 12 | `aspirant` | -0.1418 | -0.0473 | 3 | election-related terms |
| 13 | `natin` | -0.1370 | -0.0081 | 17 | function words and other |
| 14 | `sen` | -0.1335 | -0.0445 | 3 | political names and entities |
| 15 | `transparency` | -0.1269 | -0.0423 | 3 | function words and other |
| 16 | `social` | -0.1235 | -0.0412 | 3 | function words and other |
| 17 | `on` | -0.1080 | -0.0083 | 13 | function words and other |
| 18 | `fake` | -0.1017 | -0.0339 | 3 | issue-related keywords |
| 19 | `mula` | -0.0896 | -0.0179 | 5 | function words and other |
| 20 | `teachers` | -0.0858 | -0.0215 | 4 | function words and other |

### XLM-RoBERTa (n_posts=144, qualifying=70)

| Rank | Word | Summed Attr | Mean Attr | Doc Freq | Category |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | `ng` | -1.1878 | -0.0128 | 93 | function words and other |
| 2 | `presidential` | -0.5682 | -0.0210 | 27 | political names and entities |
| 3 | `desisyon2022` | -0.5317 | -0.0591 | 9 | hashtags and meme phrases |
| 4 | `bongbong` | -0.4631 | -0.0463 | 10 | political names and entities |
| 5 | `duterte` | -0.3973 | -0.1324 | 3 | political names and entities |
| 6 | `halalan2022` | -0.3625 | -0.0330 | 11 | hashtags and meme phrases |
| 7 | `ayon` | -0.3227 | -0.0461 | 7 | function words and other |
| 8 | `votesafepilipinas` | -0.2317 | -0.0772 | 3 | hashtags and meme phrases |
| 9 | `said` | -0.1815 | -0.0454 | 4 | function words and other |
| 10 | `laban` | -0.1594 | -0.0319 | 5 | Taglish expressions and slang |
| 11 | `marami` | -0.1437 | -0.0479 | 3 | function words and other |
| 12 | `bir` | -0.1407 | -0.0469 | 3 | issue-related keywords |
| 13 | `bansa` | -0.1238 | -0.0413 | 3 | function words and other |
| 14 | `samasamatayopilipino` | -0.1233 | -0.0411 | 3 | hashtags and meme phrases |
| 15 | `isang` | -0.1185 | -0.0197 | 6 | function words and other |
| 16 | `breaking` | -0.1173 | -0.0235 | 5 | issue-related keywords |
| 17 | `card` | -0.1116 | -0.0372 | 3 | issue-related keywords |
| 18 | `nle2022` | -0.1109 | -0.0277 | 4 | hashtags and meme phrases |
| 19 | `gobyerno` | -0.1011 | -0.0337 | 3 | political names and entities |
| 20 | `also` | -0.0918 | -0.0306 | 3 | function words and other |

## 5. Contrast Group (Predicted Credible, Both Directions, df >= 3)

### RoBERTa-Tagalog (n_posts=15, qualifying toward NC=10, toward Cr=10, dropped @mention/URL=14)

**Toward Not Credible (+)**: showing 10 qualifying words (< 20 due to small group size n=15 at df >= 3).

| Rank | Word | Summed Attr | Mean Attr | Doc Freq | Category |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | `ang` | 0.4963 | 0.0414 | 12 | function words and other |
| 2 | `ng` | 0.1910 | 0.0159 | 12 | function words and other |
| 3 | `halalan2022` | 0.1389 | 0.0463 | 3 | hashtags and meme phrases |
| 4 | `mga` | 0.1236 | 0.0177 | 7 | function words and other |
| 5 | `na` | 0.1154 | 0.0115 | 10 | function words and other |
| 6 | `isang` | 0.0926 | 0.0231 | 4 | function words and other |
| 7 | `balota` | 0.0650 | 0.0217 | 3 | election-related terms |
| 8 | `hindi` | 0.0542 | 0.0181 | 3 | function words and other |
| 9 | `desisyon2022` | 0.0439 | 0.0146 | 3 | hashtags and meme phrases |
| 10 | `at` | 0.0078 | 0.0011 | 7 | function words and other |

**Toward Credible (-)**: showing 10 qualifying words (< 20 due to small group size n=15 at df >= 3).

| Rank | Word | Summed Attr | Mean Attr | Doc Freq | Category |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | `ayon` | -0.3347 | -0.1116 | 3 | function words and other |
| 2 | `ni` | -0.2350 | -0.0392 | 6 | function words and other |
| 3 | `comelec` | -0.1849 | -0.0370 | 5 | political names and entities |
| 4 | `sa` | -0.1764 | -0.0136 | 13 | function words and other |
| 5 | `basahin` | -0.1402 | -0.0467 | 3 | function words and other |
| 6 | `para` | -0.0599 | -0.0200 | 3 | function words and other |
| 7 | `eleksyon` | -0.0355 | -0.0118 | 3 | election-related terms |
| 8 | `marcos` | -0.0306 | -0.0102 | 3 | political names and entities |
| 9 | `presidential` | -0.0243 | -0.0081 | 3 | political names and entities |
| 10 | `ito` | -0.0062 | -0.0021 | 3 | function words and other |

### mBERT (n_posts=7, qualifying toward NC=0, toward Cr=8, dropped @mention/URL=4)

**Toward Not Credible (+)**: showing 0 qualifying words (< 20 due to small group size n=7 at df >= 3).

**Toward Credible (-)**: showing 8 qualifying words (< 20 due to small group size n=7 at df >= 3).

| Rank | Word | Summed Attr | Mean Attr | Doc Freq | Category |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | `sa` | -0.2136 | -0.0534 | 4 | function words and other |
| 2 | `presidential` | -0.1579 | -0.0526 | 3 | political names and entities |
| 3 | `of` | -0.1021 | -0.0340 | 3 | function words and other |
| 4 | `na` | -0.0795 | -0.0199 | 4 | function words and other |
| 5 | `ni` | -0.0438 | -0.0110 | 4 | function words and other |
| 6 | `the` | -0.0413 | -0.0138 | 3 | function words and other |
| 7 | `ang` | -0.0321 | -0.0107 | 3 | function words and other |
| 8 | `ng` | -0.0316 | -0.0105 | 3 | function words and other |

### XLM-RoBERTa (n_posts=8, qualifying toward NC=0, toward Cr=16, dropped @mention/URL=4)

**Toward Not Credible (+)**: showing 0 qualifying words (< 20 due to small group size n=8 at df >= 3).

**Toward Credible (-)**: showing 16 qualifying words (< 20 due to small group size n=8 at df >= 3).

| Rank | Word | Summed Attr | Mean Attr | Doc Freq | Category |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | `ng` | -0.3475 | -0.0496 | 7 | function words and other |
| 2 | `ang` | -0.3117 | -0.0390 | 8 | function words and other |
| 3 | `presidential` | -0.2853 | -0.0713 | 4 | political names and entities |
| 4 | `sa` | -0.2413 | -0.0302 | 8 | function words and other |
| 5 | `leni` | -0.2160 | -0.0540 | 4 | political names and entities |
| 6 | `comelec` | -0.1635 | -0.0545 | 3 | political names and entities |
| 7 | `isang` | -0.1580 | -0.0395 | 4 | function words and other |
| 8 | `city` | -0.0997 | -0.0332 | 3 | function words and other |
| 9 | `na` | -0.0892 | -0.0149 | 6 | function words and other |
| 10 | `ni` | -0.0849 | -0.0142 | 6 | function words and other |
| 11 | `ito` | -0.0582 | -0.0194 | 3 | function words and other |
| 12 | `mga` | -0.0533 | -0.0133 | 4 | function words and other |
| 13 | `robredo` | -0.0298 | -0.0074 | 4 | political names and entities |
| 14 | `rally` | -0.0138 | -0.0046 | 3 | election-related terms |
| 15 | `candidate` | -0.0059 | -0.0020 | 3 | election-related terms |
| 16 | `at` | -0.0015 | -0.0004 | 4 | function words and other |

## 6. Category Counts per Model (Primary Top-20 Lists)

| Category | RoBERTa-Tagalog | mBERT | XLM-RoBERTa |
| --- | ---: | ---: | ---: |
| political names and entities | 3 | 5 | 3 |
| election-related terms | 1 | 2 | 2 |
| Taglish expressions and slang | 0 | 0 | 0 |
| hashtags and meme phrases | 4 | 3 | 0 |
| issue-related keywords | 0 | 0 | 0 |
| function words and other | 12 | 10 | 15 |

## 7. Cross-Model Comparison (G.3)

### Pairwise Jaccard Overlap & Shared / Unique Words

| Pair / Subset | Metric / Count | Words |
| --- | --- | --- |
| RoBERTa-Tagalog \| mBERT | Jaccard 0.4286 (12/28) | ang, at, ay, debate, leni, look, mga, na, ng, presidential, robredo, voteph |
| RoBERTa-Tagalog \| XLM-RoBERTa | Jaccard 0.2121 (7/33) | at, ay, hindi, ito, mga, na, robredo |
| mBERT \| XLM-RoBERTa | Jaccard 0.2500 (8/32) | at, ay, eleksyon, marcos, mga, na, robredo, sa |
| In all three | 5 | at, ay, mga, na, robredo |
| In two only (RoBERTa-Tagalog & mBERT) | 7 | ang, debate, leni, look, ng, presidential, voteph |
| In two only (mBERT & XLM-RoBERTa) | 3 | eleksyon, marcos, sa |
| In two only (RoBERTa-Tagalog & XLM-RoBERTa) | 2 | hindi, ito |
| Only in RoBERTa-Tagalog | 6 | eleksyon2022, halalan2022, is, phvote, yan, yung |
| Only in mBERT | 5 | comelec, nga, ourvoteourfuture, pilipinasdebates2022, the |
| Only in XLM-RoBERTa | 10 | a, audit, candidate, i, itong, jr, kay, kung, of, to |

### Candidate Names (with Rank) & Tagalog/Taglish Counts (Primary Lists)

| Model | Candidate Names (Rank) | Tagalog / Taglish Count | Tagalog / Taglish Words |
| --- | --- | ---: | --- |
| RoBERTa-Tagalog | leni (#5), robredo (#10) | 12/20 | ang, na, ng, mga, at, ay, halalan2022, hindi, yung, eleksyon2022, ito, yan |
| mBERT | leni (#2), marcos (#8), robredo (#10) | 10/20 | ng, ang, sa, na, eleksyon, mga, ay, pilipinasdebates2022, nga, at |
| XLM-RoBERTa | robredo (#2), marcos (#5) | 11/20 | at, eleksyon, na, hindi, ay, sa, kay, mga, kung, itong, ito |

- **Candidate concentration in issue categories**: **not assessed** — issue_category tags exist for 0/152 posts in taglish_test.csv and 46/152 (30.3%) when joined to annotation_tab_import.csv, below the 50% (76/152) threshold.

## 8. Corpus Comparison on the 152 Posts (G.4, Descriptive Only)

### Platform & Label Counts

| Slice | n | X | Facebook |
| --- | ---: | ---: | ---: |
| All posts | 152 | 113 | 39 |
| Not credible (label=0) | 34 | 10 | 24 |
| Credible (label=1) | 118 | 103 | 15 |

### Tag Coverage (152 Posts)

| Field | In `taglish_test.csv` | Joined from `annotation_tab_import.csv` |
| --- | ---: | ---: |
| `candidate_political_actor` | 0/152 (0.0%) | 50/152 (32.9%) |
| `institution mentioned` | 0/152 (0.0%) | 13/152 (8.6%) |
| `issue_category` | 0/152 (0.0%) | 46/152 (30.3%) |
| `claim_type` | 0/152 (0.0%) | 46/152 (30.3%) |
| `language_pattern` | 0/152 (0.0%) | 128/152 (84.2%) |

### Candidate Mentions by Label

| Candidate | All Posts (n=152) | Not Credible (n=34) | Credible (n=118) |
| --- | ---: | ---: | ---: |
| Marcos | 33 (21.7%, 51 mentions) | 7 (20.6%) | 26 (22.0%) |
| Robredo | 47 (30.9%, 92 mentions) | 10 (29.4%) | 37 (31.4%) |
| Duterte | 7 (4.6%, 10 mentions) | 3 (8.8%) | 4 (3.4%) |
| Pacquiao | 2 (1.3%, 2 mentions) | 0 (0.0%) | 2 (1.7%) |
| Moreno | 2 (1.3%, 3 mentions) | 0 (0.0%) | 2 (1.7%) |
| Lacson | 3 (2.0%, 5 mentions) | 1 (2.9%) | 2 (1.7%) |
| Sotto | 2 (1.3%, 4 mentions) | 0 (0.0%) | 2 (1.7%) |
| Pangilinan | 6 (4.0%, 11 mentions) | 0 (0.0%) | 6 (5.1%) |
| *Any candidate* | 83 (54.6%) | 18 (52.9%) | 65 (55.1%) |

### Top 30 Content Words (All Posts, Not Credible, Credible)

| Rank | All Posts (tf, df) | Not Credible (tf, df) | Credible (tf, df) |
| ---: | --- | --- | --- |
| 1 | `leni` (46, 37) | `leni` (10, 8) | `robredo` (39, 32) |
| 2 | `robredo` (44, 37) | `robredo` (5, 5) | `leni` (36, 29) |
| 3 | `presidential` (37, 31) | `marcos` (5, 4) | `presidential` (34, 29) |
| 4 | `comelec` (36, 34) | `president` (4, 4) | `comelec` (33, 31) |
| 5 | `marcos` (31, 28) | `kailangan` (4, 3) | `eleksyon` (28, 27) |
| 6 | `eleksyon` (29, 28) | `people` (4, 3) | `marcos` (26, 24) |
| 7 | `candidate` (17, 17) | `asia` (3, 3) | `candidate` (17, 17) |
| 8 | `vice` (17, 15) | `comelec` (3, 3) | `vice` (15, 13) |
| 9 | `president` (16, 14) | `dapat` (3, 3) | `halalan2022` (13, 13) |
| 10 | `halalan2022` (13, 13) | `tapos` (3, 3) | `president` (12, 10) |
| 11 | `debate` (13, 12) | `presidential` (3, 2) | `jr` (11, 11) |
| 12 | `survey` (13, 11) | `vaccination` (3, 2) | `debate` (11, 10) |
| 13 | `jr` (12, 12) | `work` (3, 1) | `survey` (11, 9) |
| 14 | `vp` (12, 11) | `alam` (2, 2) | `desisyon2022` (10, 10) |
| 15 | `kailangan` (12, 9) | `balota` (2, 2) | `vp` (10, 10) |
| 16 | `bongbong` (11, 11) | `bbm` (2, 2) | `rally` (10, 8) |
| 17 | `rally` (11, 9) | `bongbong` (2, 2) | `2022` (9, 9) |
| 18 | `2022` (10, 10) | `breaking` (2, 2) | `bongbong` (9, 9) |
| 19 | `desisyon2022` (10, 10) | `card` (2, 2) | `kandidato` (9, 9) |
| 20 | `kandidato` (10, 10) | `cnn` (2, 2) | `araw` (9, 6) |
| 21 | `dapat` (9, 7) | `debate` (2, 2) | `elections` (8, 8) |
| 22 | `araw` (9, 6) | `grabe` (2, 2) | `kailangan` (8, 6) |
| 23 | `elections` (8, 8) | `media` (2, 2) | `buong` (7, 7) |
| 24 | `balota` (7, 7) | `million` (2, 2) | `eleksyon2022` (7, 7) |
| 25 | `buong` (7, 7) | `norte` (2, 2) | `city` (7, 5) |
| 26 | `eleksyon2022` (7, 7) | `own` (2, 2) | `election` (6, 6) |
| 27 | `tapos` (7, 7) | `pera` (2, 2) | `kiko` (6, 5) |
| 28 | `news` (7, 6) | `philippines` (2, 2) | `news` (6, 5) |
| 29 | `tao` (7, 6) | `producer` (2, 2) | `tao` (6, 5) |
| 30 | `totoo` (7, 6) | `pulse` (2, 2) | `totoo` (6, 5) |

### Top 20 Bigrams (All Posts, Not Credible, Credible)

| Rank | All Posts (tf, df) | Not Credible (tf, df) | Credible (tf, df) |
| ---: | --- | --- | --- |
| 1 | `leni robredo` (29, 28) | `leni robredo` (3, 3) | `leni robredo` (26, 25) |
| 2 | `presidential candidate` (16, 16) | `bongbong marcos` (2, 2) | `presidential candidate` (16, 16) |
| 3 | `bongbong marcos` (11, 11) | `cnn philippines` (2, 2) | `bongbong marcos` (9, 9) |
| 4 | `vice president` (11, 11) | `pulse asia` (2, 2) | `vice president` (9, 9) |
| 5 | `vp leni` (10, 9) | `vaccination card` (2, 2) | `marcos jr` (8, 8) |
| 6 | `marcos jr` (9, 9) | `vice president` (2, 2) | `vp leni` (8, 8) |
| 7 | `president leni` (8, 8) | `vp leni` (2, 1) | `president leni` (7, 7) |
| 8 | `eleksyon 2022` (4, 4) | `12.3-m unliquidated` (1, 1) | `eleksyon 2022` (4, 4) |
| 9 | `presidential debate` (4, 4) | `20 pieces` (1, 1) | `abscbnfactcheck rating` (3, 3) |
| 10 | `pulse asia` (4, 4) | `5.2 million` (1, 1) | `elections comelec` (3, 3) |
| 11 | `abscbnfactcheck rating` (3, 3) | `61m balota` (1, 1) | `fake news` (3, 3) |
| 12 | `asia survey` (3, 3) | `70 million` (1, 1) | `ferdinand marcos` (3, 3) |
| 13 | `elections comelec` (3, 3) | `active transport` (1, 1) | `kiko pangilinan` (3, 3) |
| 14 | `fake news` (3, 3) | `added kailangan` (1, 1) | `piolo pascual` (3, 3) |
| 15 | `ferdinand marcos` (3, 3) | `agri sector` (1, 1) | `pres leni` (3, 3) |
| 16 | `kiko pangilinan` (3, 3) | `among people` (1, 1) | `presidential aspirant` (3, 3) |
| 17 | `piolo pascual` (3, 3) | `angat buhay` (1, 1) | `presidential debate` (3, 3) |
| 18 | `pres leni` (3, 3) | `ano'ng mangyayari` (1, 1) | `rating false` (3, 3) |
| 19 | `presidential aspirant` (3, 3) | `anti-something platform` (1, 1) | `social media` (3, 3) |
| 20 | `presidential candidates` (3, 3) | `anywhere tapos` (1, 1) | `tsekph factsfirstph` (3, 3) |

### Primary-List Predictors vs Corpus Lists (Per Model)

| Model | In Corpus Top-30 / Top-20 Bigram Lists | Not in Corpus Lists |
| --- | --- | --- |
| RoBERTa-Tagalog | (6/20) leni, halalan2022, robredo, eleksyon2022, presidential, debate | (14/20) ang, na, ng, mga, at, ay, look, voteph, hindi, yung, phvote, ito, yan, is |
| mBERT | (7/20) leni, eleksyon, marcos, robredo, comelec, presidential, debate | (13/20) ng, ang, sa, na, mga, ay, voteph, pilipinasdebates2022, look, the, nga, ourvoteourfuture, at |
| XLM-RoBERTa | (5/20) robredo, eleksyon, marcos, jr, candidate | (15/20) at, na, hindi, of, ay, to, a, sa, kay, mga, kung, i, itong, audit, ito |
