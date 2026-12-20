# Reconstructing the expanded measurements

[The public example](README.md) starts with parallel sentences. This page covers the larger system. Its **24.3702 Tensor2Tensor BLEU** on the 3,003-sentence monitored test is a conditional result. It depends on German translations from a particular ensemble, including an incumbent already at **24.3645**. The last stage learns to choose a small number of further changes. Supplying different translations changes both its training examples and the decisions available at inference.

## Where reproduction starts

You can rebuild all the selector inputs from **ranked translations, drafts, bilingual text, alignments and German language models**. The supplied code fits the tables and rebuilds the alignments and language models. No precomputed feature arrays are required.

| Material | What is provided here |
| --- | --- |
| Parallel evidence | Extraction, partition, seeded alignments, native training code and two word language models from three pinned archives |
| German domain models | Preparation of the three bilingual streams and truecaser from the historical releases. Estimation and interpolation from 12 prepared streams, or packing from two ARPAs |
| Human training answers | Extraction of the 4,851 earlier pairs from the organizers' WMT14 development archive |
| Ranked German, drafts and incumbents | Importers for printed rankings and Moses lists. Supply the original translations or generate replacements with your own models |
| Proposals, clipped votes, training labels, bilingual and language scores, final decisions | Complete source and per-stage file digests |

The historical ensemble combined different trained search systems, factored linguistic resources and intermediate decisions. Some training text and tools require separate access. The original rankings, drafts and incumbents cannot be recovered from the word models or the public baseline alone. [five.sh](five.sh) supplies an executable example using public substitutes. It does not reproduce the monitored result.

## Verification boundary

* Rebuilding from the parallel archives reproduced the 4,492,261 bilingual pairs, the seeded links and both trie models. Training the native estimators on these pairs and links reproduced all 32 files. The separate 2014 preparation reproduced the truecaser and all three domain streams from 4,458,470 cleaned pairs. Extracting earlier news and importing the original printed rankings also reproduced the recorded files.
* We verified the prepared German training streams against their digests and repacked both original SRILM mixtures into byte-identical probing models. We exercised SRILM estimation and mixing with 40,000 rows from each stream. Full-scale SRILM estimation and retraining of the five upstream decoders were outside this verification.
* Using the recorded translations and language resources, an isolated run regenerated the training and evaluation matrices, refit the selector and matched the [final output digests](FORMAT.md). Neither the digest checker nor the original final outputs participate in inference.

## Build

Use the Python environment and pinned native tools from [README.md](README.md). Run these blocks in order from this directory. Use fresh output directories. All stored text is UTF-8 with a final LF. The full run needs tens of GiB of RAM and temporary disk. The selector alone used 14.4 GiB with five workers. The native binary tables use the Linux x86-64 layout. Set `JOBS` for the machine and keep `--concurrent 1` to run one measurement program at a time.

```bash
set -euo pipefail
export JOBS=8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
make -j"$JOBS" -f native/Makefile
python -m unittest -v
r=work/replay
mkdir -p "$r" work/archives
```

[reference.json](reference.json) contains SHA-256 digests. `verify.py` reads gzip streams after decompression and all other files as stored. NumPy formats use the pinned versions. Exact-file checks in the following sections are for matching the recorded inputs. Omit them when using other corpora, trained models or search outputs. A failure identifies which files differ.

## 1. Bilingual evidence

Obtain the following archives from the providers under their terms. Place the original bytes in `work/archives/`. Section 1 uses the first three archives. Section 2 optionally uses the multi-pair Europarl archive and v9 alongside Common Crawl. Section 3 uses only `dev.tgz`.

| Local name | Origin |
| --- | --- |
| `europarl.tgz` | [Europarl v7, German–English pair](https://www.statmt.org/europarl/v7/de-en.tgz) |
| `commoncrawl.tgz` | [WMT parallel Common Crawl](https://www.statmt.org/wmt13/training-parallel-commoncrawl.tgz) |
| `news-commentary.tgz` | [News Commentary v11](https://data.statmt.org/wmt16/translation-task/training-parallel-nc-v11.tgz) |
| `training-parallel-europarl-v7.tgz` | [WMT multi-pair Europarl v7](https://www.statmt.org/wmt13/training-parallel-europarl-v7.tgz) |
| `training-parallel-nc-v9.tgz` | [WMT14 News Commentary v9](https://www.statmt.org/wmt14/training-parallel-nc-v9.tgz) |
| `dev.tgz` | [WMT14 development archive](https://www.statmt.org/wmt14/dev.tgz) |

```bash
python corpus.py work/archives "$r/bitext" --jobs "$JOBS"
python align.py "$r/bitext"
python verify.py bitext "$r/bitext"
bash fit_evidence.sh "$r/bitext/clean" "$r/bitext/aligned.gdfa" "$r/models"
bash fit_lms.sh "$r/bitext/clean.de" "$r/models"
```

* [corpus.py](corpus.py) verifies the first three downloads and joins their English and German members in table order. It applies the 2017 Moses tokenizer with case intact, followed by the 1–80 word cleaner. This gives 4,500,966 pairs from 4,562,102. The original evidence models reserved 8,192 other bilingual ranking examples. The script reconstructs their deterministic selection without consulting evaluation data. Removing normalized matches on either side drops 8,705 rows, leaving **4,492,261**. These reserved examples are separate from the 4,851 news pairs used by the final fit.
* [align.py](align.py) fetches [eflomal at a fixed revision](https://github.com/robertostling/eflomal/tree/1fe2a43e3667fb2461736ddb48783ab0cf98a171). It builds a local seed-controlled copy for x86-64-v3. It uses one chain per direction, seeds 1729 and 1730, models 1–3 for 2, 1 and 2 iterations respectively, null prior 0.2 and grow-diag-final-and. To supply your own data, start with `clean.en`, `clean.de` and `aligned.gdfa`. Use one tokenized pair and one line of space-separated, zero-based `englishIndex-germanIndex` links per row.
* [fit_evidence.sh](fit_evidence.sh) builds sentence postings, source-conditioned German contexts, lexical frequencies, contextual translation preferences in both directions, competition for word links, bilingual span counts and orientation estimates. The contextual estimators need at least one ambiguous word **in each direction** with at least 16 alignment links and at least three links to each of two different words. A one-to-one dictionary cannot train them. The context index also needs recurring German sequences up to order four. Use a substantial corpus. Setting `PARALLEL_FITS=1` increases memory and CPU demand.
* [fit_lms.sh](fit_lms.sh) builds `forward.klm` and `reverse.klm` with KenLM in trie format, order five, modified Kneser–Ney smoothing and `--prune 0 0 1`. Reversal operates on words within each sentence. The optional discount fallback matters on sparse samples.

## 2. German domain scores

**With existing models**, put `truecase.de` and the probing-format KenLM five-grams `small.klm` and `news.klm` in `$r/models/`. The first field on each truecaser line supplies the preferred capitalization. The domain models use truecased German and `@-@` for the hyphen marker. The two trie models score the original scoring tokens. Check all 32 bilingual files and five language resources together.

```bash
python verify.py models "$r/models"
```

**From German training streams**, follow this optional reconstruction before the models check. [domain_text.py](domain_text.py) uses the official Europarl, parallel Common Crawl and v9 News Commentary archives. [training_exclusions.json](training_exclusions.json) lists zero-based training rows excluded for normalized English overlap with tuning or evaluation material. This is a training partition manifest. It contains no evaluation text and plays no role at inference. After dropping 506 Europarl and 59 News Commentary rows, the script applies the March 2014 Moses aggressive tokenizer, fits the truecasers on 4,520,055 pairs, truecases and cleans to lengths 1–80 with the default ratio 9. It checks all four outputs.

```bash
git init -q work/tools/period
git -C work/tools/period fetch --depth 1 https://github.com/moses-smt/mosesdecoder.git 4ea250e1fe419e12d1dc82dad9993db7548e9dca
git -C work/tools/period checkout -q --detach FETCH_HEAD
python domain_text.py work/archives "$r/domains"
cp "$r/domains/truecase.de" "$r/models/"
```

Supply the remaining nine files in `$r/domains/`. [WMT14's data catalog](https://www.statmt.org/wmt14/translation-task.html) identifies the original monolingual releases.

| German text | Prepared sentences | Preparation in the recorded run |
| --- | ---: | --- |
| `europarl.de`, `commoncrawl.de`, `news-commentary.de` | 1,884,032 / 2,374,428 / 200,010 | Produced above, in original sentence order |
| `europarl-extra.de`, `news-commentary-extra.de` | 397,684 combined | Separate WMT14 Europarl v7 and News Commentary monolingual releases, excluding duplicates within the supplements and matches to the cleaned parallel German |
| `news-2007.de` through `news-2013.de` | 82,270,948 combined | Seven German News Crawl years, publication order within each year, deduplicated within year |

These nine prepared streams are an external dependency. The historical preparation rejected invalid, empty or NUL-containing rows and screened for exact sentences and overlapping 12-word windows against protected text before and after tokenization. Those fingerprints served only to reject training rows. It used Moses `tokenizer.perl -a -q -l de`, then `truecase.perl --model truecase.de`. The original rejection indices and raw monolingual text are excluded from this distribution. Verify the prepared files by digest. The word models here use 1,536,896,222 supplemental German tokens in total. A further 247,602,939 Reuters tokens from 1996–2012 contributed to the upstream searches.

[domains.sh](domains.sh) expects user-installed SRILM tools for the first two commands. The recorded estimators used `ngram-count` 1.7.0-lite and `ngram` 1.6.0. Each model uses order five with `-interpolate -kndiscount -unk`. The probability mixture weights were estimated on earlier 2008–12 news and are fixed in the script. The small model mixes Europarl, Common Crawl and News Commentary with weights 0.274266, 0.352955 and 0.372779. The news model appends the supplements to their respective domains and uses weights 0.108146, 0.064376, 0.227533 and 0.599945 for those three domains and pooled News Crawl. If you have the original `small.arpa.gz` and `news.arpa.gz`, put them in `$r/mixtures/` and start at `pack`. This skips SRILM.

```bash
python verify.py domains "$r/domains"
bash domains.sh estimate "$r/domains" "$r/components"
bash domains.sh mix "$r/components" "$r/mixtures"
bash domains.sh pack "$r/mixtures" "$r/probing"
cp "$r/probing/"{small,news}.klm "$r/models/"
python verify.py models "$r/models"
```

For a simpler custom run, replace the two-argument `fit_lms.sh` command in section 1 with the following command. It trains all four models with KenLM from your prepared German text. It uses the two supplied truecased streams as stand-ins for the mixtures.

```bash
bash fit_lms.sh "$r/bitext/clean.de" "$r/models" truecase.de small.true.de news.true.de
```

## 3. Supply the initial translations

Only the fit batch contains answers. [earlier.py](earlier.py) reads the 2008–12 source and reference SGML from the organizers' archive in year and segment order. Among 13,071 pairs, 4,857 have English or German as the original document language. Six have no common record across the searches. Their zero-based **training** positions are recorded in `UNPAIRED`. This recovers 3,636 pairs from 2008–11 and 1,215 from 2012. The final selector fits on the union. The validation and test translations never enter that fit.

```bash
python earlier.py work/archives/dev.tgz "$r/earlier"
val=$(python evaluate.py source validation)
```

For the recorded replay supply a directory `$r/search/SPLIT/` for each of `fit`, `validation` and `test`. Preserve sentence order.

| File | Exact meaning |
| --- | --- |
| `printed.jsonl.gz` | One line per source, encoded as `[anchor, [list1, list2, list3, list4, list5]]`. Each list contains nonempty detokenized German strings in best-first order. The anchor is the ensemble's earlier consensus string, interned first with no vote unless present in a list. Use JSON with literal UTF-8 and separators `(",", ":")` for hash checks. For new inputs the anchor can be `null`. |
| `draft.de` | German text on which to propose replacements. Fit uses earlier news translations aligned to the extracted IDs. The recorded inference drafts came after whole-sentence selection that balanced changes in token count across sentences. |
| `prior.de` | Inference only. A later incumbent containing phrase, insertion and deletion decisions. These are the translations preserved unless a compatible further edit wins. Required for exact replay. |

The five searches and their **maximum observed numbers of entries per sentence** were an Edinburgh-style factored phrase system (200), forward phrase search (200), reverse search (64), hierarchical chart search (64) and word-piece search (128). The first used the 4,458,470-pair historical preparation. The next four used the overlapping 4,500,966-pair preparation. These counts describe the archived lists. They leave decoder parameters and ranking ties unspecified. Upstream weight tuning included validation data. Supply all available ranks including repetitions. There were 2,085,821 ranked translations for fit, 1,617,882 for validation and 1,678,178 for the monitored test.

```bash
python verify.py printed "$r/search/fit/printed.jsonl.gz" --split fit
python verify.py printed "$r/search/validation/printed.jsonl.gz" --split validation
python ranks.py fit "$r/earlier/input.en" "$r/inputs/fit" \
    --answers "$r/earlier/answers.de" --draft "$r/search/fit/draft.de" \
    --printed "$r/search/fit/printed.jsonl.gz"
python ranks.py validation "$val" "$r/inputs/validation" \
    --draft "$r/search/validation/draft.de" --prior "$r/search/validation/prior.de" \
    --printed "$r/search/validation/printed.jsonl.gz"
```

**With your own Moses searches**, replace `--printed FILE` with five positional prefixes immediately after the output directory. Each `PREFIX.nbest` lists consecutive sentence IDs starting at zero with `|||` fields. `PREFIX.de` contains one detokenized translation per ranked row in the same order. Omitting `--draft` uses the top choice of the first search. Omitting `--prior` starts from the draft itself. Keep the order of systems fixed and separate decoder training from supervised selector examples. [five.sh](five.sh) demonstrates the Moses interface with five distortion limits.

Alternatively supply the outputs of [ranks.py](ranks.py) directly. They consist of `input.en`, `draft.de` and `lists.jsonl.gz`, plus `answers.tok.de` only for training or the optional `prior.de` at inference. Each compressed JSON line is `[forms, rankings]`. Forms are the scoring-token strings for distinct **printed** translations in first appearance order, including the anchor when supplied. Rankings are five lists of zero-based indices into forms. Different printed strings can map to identical scoring tokens.

## 4. Generate, fit and evaluate

```bash
for split in fit validation; do
    python verify.py inputs "$r/inputs/$split" --split "$split"
    python propose.py "$split" "$r/inputs/$split" "$r/models" "$r/$split" --jobs "$JOBS" --historical-compounds
    python measure.py "$split" "$r/models" "$r/$split" --jobs "$JOBS"
    python verify.py batch "$r/$split" --split "$split"
done
OMP_NUM_THREADS=1 python run.py --workers 5 fit "$r/fit" "$r/selector.json"
python run.py --workers 5 translate "$r/validation" "$r/selector.json" "$r/validation.de" --split validation
python evaluate.py score validation --hyp "$r/validation.de"
```

[propose.py](propose.py) looks up translations for an English span of up to seven words and also combines translations of adjacent spans covering up to eight words. Both straight and inverted orders are possible. Where an old wording matches the draft, the search trims common ends and keeps whole-word alternatives with an absolute length change of at most five. Each ranking carries unit mass with normalized reciprocal-rank weights. The native vote counters clip repeated n-gram occurrences separately. Training answers have a dedicated count column excluded from the votes.

[measure.py](measure.py) checks that detokenized alternatives survive scoring tokenization, scores the changed windows of four language models, and adds bilingual, reordering, local context and word competition evidence. It packs the [selector arrays](FORMAT.md). The expanded replay matched all 307 columns for **1,825,354 fit, 1,137,011 validation and 1,105,510 monitored-test proposals**. Column agreement is a stronger check than equal rounded BLEU.

Run the next block only for a designated evaluation on the full **monitored** test. It requires the recorded test inputs for a matching replay.

```bash
test_en=$(python evaluate.py source test --final-eval)
python verify.py printed "$r/search/test/printed.jsonl.gz" --split test --final-eval
python ranks.py test "$test_en" "$r/inputs/test" --final-eval \
    --draft "$r/search/test/draft.de" --prior "$r/search/test/prior.de" \
    --printed "$r/search/test/printed.jsonl.gz"
python verify.py inputs "$r/inputs/test" --split test --final-eval
python propose.py test "$r/inputs/test" "$r/models" "$r/test" --jobs "$JOBS" --historical-compounds --final-eval
python measure.py test "$r/models" "$r/test" --jobs "$JOBS" --final-eval
python verify.py batch "$r/test" --split test --final-eval
python run.py --workers 5 translate "$r/test" "$r/selector.json" "$r/test.de" --split test --final-eval
python evaluate.py score test --hyp "$r/test.de" --final-eval
```
