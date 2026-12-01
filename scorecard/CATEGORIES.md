# Frozen Predictor Categories (2026-12-01)

This specification defines the 10 fixed content categories used in the predictor scorecard (`scorecard/categories.py`). Lists were frozen on **2026-12-01** before inspecting model scores or Taglish labels.

Shared lists (`HEARSAY_TERMS`, `EN_FUNCTION_WORDS`, `TL_FUNCTION_WORDS`) are imported directly from `src/build_features.py`.

## Boundary & Overlap Rules
- Token/word categories match whole words with boundaries `(?<![#@/\w])...(?!\w)` so matches do not fire inside URLs, `#hashtags`, or `@mentions`.
- Multi-word phrases match longest-first.
- `candidate_names` matches **capitalised or all-caps forms only** (per `.agy/tasks/T02_name_audit.md`, Decision 4).
- All other word lists match case-insensitively.
- **Documented overlaps in source lists**:
  - `daw` and `raw` appear in both `hearsay_attribution` (`HEARSAY_TERMS`) and `tagalog_function` (`TL_FUNCTION_WORDS` in `src/build_features.py`). Both lists are preserved verbatim from `src/build_features.py`.
  - `at` appears in both `english_function` (`EN_FUNCTION_WORDS`) and `tagalog_function` (`TL_FUNCTION_WORDS` in `src/build_features.py`).
- **Control words**: Eligible control words are whitespace tokens containing at least one alphanumeric character that do not overlap a match from **any** of the 10 categories.

---

## 1. `candidate_names`
Whole word, capitalised or all-caps forms only. `"sara"` matches only when directly followed by `"Duterte"`.
- `marcos`: `marcos`, `bongbong`, `BBM`
- `robredo`: `robredo`, `leni`
- `duterte`: `duterte`, `digong`, `rodrigo`, `sara duterte`
- `pacquiao`: `pacquiao`
- `moreno`: `moreno`, `isko`
- `lacson`: `lacson`
- `sotto`: `sotto`
- `pangilinan`: `pangilinan`, `kiko`

## 2. `election_terms`
Case-insensitive whole-word list (14 terms):
- `comelec`, `boto`, `bumoto`, `halalan`, `eleksyon`, `election`, `vote`, `voter`, `balota`, `ballot`, `kampanya`, `campaign`, `rally`, `survey`

## 3. `news_outlets`
Case-insensitive whole-word/phrase list of Philippine and wire news outlets (46 entries, matched longest-first; excludes `comelec` which belongs to `election_terms`, and omits ambiguous short words such as `afp`, `abante`, `bandera`, `star`, `tempo`):
- `abs-cbn news`, `abs-cbn`, `abs cbn`, `abscbn`, `gma news`, `gma network`, `gmanews`, `gmanetwork`, `gma`, `philippine daily inquirer`, `inquirer`, `rappler`, `philstar`, `philippine star`, `pilipino star ngayon`, `cnn philippines`, `cnnphilippines`, `manila bulletin`, `manilabulletin`, `news5`, `tv5`, `untv`, `ptv`, `philippine news agency`, `pna`, `vera files`, `verafiles`, `tsek.ph`, `bombo radyo`, `dzrh`, `dzmm`, `dzbb`, `teleradyo`, `mindanews`, `interaksyon`, `sunstar`, `pcij`, `manila times`, `daily tribune`, `businessworld`, `bbc`, `reuters`, `associated press`, `bloomberg`, `smni`, `net25`

## 4. `hearsay_attribution`
`HEARSAY_TERMS` from `src/build_features.py` plus `sabi` and `according` (9 entries):
- `daw`, `raw`, `umano`, `diumano`, `sabi nila`, `ayon sa`, `balita ko`, `sabi`, `according`

## 5. `accusation_verdict`
Case-insensitive whole-word/phrase list (9 entries):
- `fake`, `fake news`, `peke`, `totoo`, `scam`, `daya`, `dayaan`, `cheat`, `cheating`

## 6. `numbers_dates`
Numeric expressions and unambiguous calendar months:
- Digits/numbers/ordinals/percentages: `\d+(?:[.,:/-]\d+)*(?:%|st|nd|rd|th)?`
- Unambiguous month names (English & Filipino/Spanish): `january`, `february`, `march`, `april`, `june`, `july`, `august`, `september`, `october`, `november`, `december`, `enero`, `pebrero`, `marso`, `abril`, `mayo`, `hunyo`, `hulyo`, `agosto`, `setyembre`, `oktubre`, `nobyembre`, `disyembre`
- Abbreviated months (and `"may"`, to avoid colliding with Tagalog `"may"` = "there is") only when adjacent to a day number (`jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec` with `1-2` digit day and optional year).

## 7. `emphasis`
Matched and transformed (rather than deleted wholesale):
- **All-caps words of 3+ letters**: whitespace tokens (excluding URLs, `#hashtags`, `@mentions`) with at least 3 alphabetic characters all in uppercase -> lowercased.
- **Runs of `!` or `?`**: `[!?]{2,}` -> dropped.
- **Emojis**: Unicode emoji ranges (`[\U0001F1E6-\U0001F1FF]{2}|[\U0001F300-\U0001FAFF\u2600-\u27BF\u231A-\u23FF]`) -> dropped.

## 8. `links_tags`
URLs, hashtags, and mentions:
- `https?://\S+`, `www\.\S+`, `(?<![\w/])#[A-Za-z0-9_]+`, `(?<![\w.])@[A-Za-z0-9_.]+`

## 9. `english_function`
`EN_FUNCTION_WORDS` from `src/build_features.py` (31 words):
- `an`, `and`, `are`, `as`, `at`, `be`, `but`, `by`, `for`, `from`, `has`, `have`, `her`, `his`, `in`, `is`, `it`, `not`, `of`, `on`, `or`, `that`, `the`, `their`, `they`, `this`, `to`, `was`, `who`, `will`, `with`

## 10. `tagalog_function`
`TL_FUNCTION_WORDS` from `src/build_features.py` (44 words):
- `ako`, `ang`, `at`, `ay`, `ba`, `dahil`, `daw`, `din`, `hindi`, `ito`, `ikaw`, `ka`, `kami`, `kasi`, `kay`, `ko`, `kung`, `lang`, `may`, `mayroon`, `mga`, `mo`, `na`, `naman`, `nang`, `nga`, `ng`, `ni`, `pa`, `pala`, `para`, `pero`, `po`, `raw`, `rin`, `sa`, `si`, `sila`, `siya`, `talaga`, `tayo`, `wala`, `walang`, `yung`
