# English → German statistical machine translation on WMT14

This directory contains a CPU phrase-based translator and the **Cautious** decision rule for selecting German phrase replacements. It uses word alignment, a phrase table, lexicalized reordering, a 5-gram language model, boosted decision trees and a length-constrained search. Neither training nor translation needs a neural model.

* **Replay 24.3702 or refit the five selectors.** [Checkpoint instructions](CHECKPOINT.md) use the original trained trees, ranked translations, drafts and feature arrays from the separate download. The monitored-test command requires `--final-eval`.
* **Regenerate the expanded draft and incumbent.** [Train the ten earlier models](CHECKPOINT.md#regenerate-the-draft-and-incumbent) on the supplied numerical examples or apply their released weights.
* **Build or load the five original searches.** [DECODERS.md](DECODERS.md) covers the trained tables, CPU toolchains, separate data requirements, alignment, estimation, MIRA, MERT and native hypothesis generation.
* **Recompute the selector measurements.** [Rebuild from rankings](CHECKPOINT.md#rebuild-from-rankings) trains both ensemble branches, recovers the draft and incumbent, recomputes all 307 feature columns and fits the selector.
* **Train from public text.** The compact recipe below builds a Moses system and learns when to edit its consensus outputs. [five.sh](five.sh) also runs the full feature pipeline on five searches from this model. Both examples can be built without any historical model files.
* **Inspect the feature pipeline.** [UPSTREAM.md](UPSTREAM.md) gives exact commands to rebuild evidence tables, ranking inputs, proposals, language scores, training labels and predictions. It identifies the original search outputs, drafts, incumbents and additional German resources required for the recorded result. [FORMAT.md](FORMAT.md) covers the array interface.

Download only the bundles needed for your starting point. [CHECKPOINT.md](CHECKPOINT.md) gives the download and verification commands. Sizes use decimal GB.

| Bundle | Files | Size | What it adds |
| --- | ---: | ---: | --- |
| `wmt14en2de` | 17 | 1.20 GB | Reproduce both scores or refit the selector. Includes all five ranked lists |
| `wmt14en2de-ensemble` | 26 | 4.40 GB | Refit ten upstream models and generate the drafts and incumbents for the two evaluation splits |
| `wmt14en2de-decoders` | 66 | 91.35 GB | Load native search models and recover the evidence models used to measure new proposals |

Only the first bundle is needed to check the reported BLEU. Exact replay uses archived intermediate measurements. Regenerating the original expanded **searches** requires additional licensed resources, including the Reuters archive. A complete run from raw public text alone has no verified 24.3702 result. See the [reproduction limits](DECODERS.md#reproduction-limits) before planning a full rebuild.

## Verified results

| Inputs and split | Sentences | Tensor2Tensor BLEU | SacreBLEU 13a | Fairseq-style BLEU | chrF2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Public stride-50, compact, newstest2013 validation | 3,000 | 11.7512 | 11.7027 | 11.7553 | 41.0757 |
| Public stride-50, five searches, newstest2013 validation | 3,000 | **11.9217** | 11.8856 | 11.9258 | 41.2168 |
| Expanded, newstest2013 validation | 3,000 | 21.7962 | 21.4416 | 21.7934 | 50.5136 |
| Expanded, newstest2014 full monitored test | 3,003 | **24.3702** | 22.8022 | 23.5329 | 53.4266 |

**24.3702 is the expanded Cautious checkpoint.** The checkpoint includes the five original systems’ candidate translations. With the original search outputs and language resources, we regenerated every proposal and measurement and refit the five regressors on 4,851 earlier news pairs with 1,825,354 proposals at 372,922 printable sites. The new implementation matched every eligibility decision, every edit choice and both output files byte for byte. The largest absolute discrepancy between corresponding model predictions was below 5 × 10⁻¹³.

The incoming translations already scored 21.7925 and 24.3645. The final decision changed 17 validation sentences and seven test sentences. The test difference was +0.0057 BLEU. The original analysis resampled articles in pairs 2,000 times and estimated a 95% interval of [−0.0008, +0.0152]. This historical interval excludes model selection. The original paired samples and resampling code are outside this release. There is no clear evidence that the small difference generalizes.

The expanded system combined one Edinburgh-style phrase search with forward, reverse, hierarchical and word-piece searches. The searches used overlapping bitext preparations of 4,458,470 and 4,500,966 cleaned pairs. The latter included News Commentary v11. Their German word models used an additional 1,784,499,161 token occurrences from News Crawl, WMT supplements and Reuters before cross-corpus deduplication. Earlier bilingual news from 2008–12 supplied 13,071 pairs, including the 4,851 above. Some upstream decoder weights used validation for tuning. Repeated test scores informed development and selection. Historical corpus filtering used overlap fingerprints to reject training rows. Test references supplied no labels or decoding features. This is a monitored benchmark with extra data. A blind, matched-data comparison with the Transformer would require a different experiment.

For both public examples the decoder sees 89,349 sampled pairs before tokenized length filtering and 88,875 afterwards. The selector sees a disjoint set of 4,485 training pairs. The compact inputs use one decoder with default weights and a smaller feature set. On all 3,000 validation sentences the public consensus draft scored 11.7415. The selector changed 1,009 sentences and scored 11.7512. The compact output's SHA-256 was `f5b6fc06e2f9ba67bc17de030f0f8e1abcf045e3d4907c66554bad548a4c234c`. The five-search run changed 1,174 sentences relative to the same draft. Its SHA-256 was `555716c943d76caed98cf7396005a0c0d0cac21931db6728be0525f9d5fb5dd0`. We evaluated both public configurations on validation only. The small differences on this split are descriptive. We did not test statistical significance for these two recipes. Compiler differences and ranking ties can affect these bytes.

## Install

The commands use Bash and assume this directory as the working directory. Use a fresh `work/` and a path without spaces. Python 3.10, GCC 11, Boost 1.74, Perl and Linux x86-64 were used for verification. For Ubuntu 22.04, install the following system packages or use equivalent local libraries.

```bash
sudo apt-get install build-essential cmake git curl python3-venv perl libboost-all-dev \
    libcmph-dev libbz2-dev liblzma-dev zlib1g-dev
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
python -m unittest -v
```

The tests use invented sentences and require no network. A Python-only installation skips three native tests. With GNU Make and a C++17 compiler with OpenMP, run all tests without downloading training data or building Moses.

```bash
make -j4 -f native/Makefile check
```

For the public training path, build [fast_align](https://github.com/clab/fast_align) and [Moses including KenLM](https://github.com/moses-smt/mosesdecoder) at the revisions pinned in [build.sh](build.sh).

```bash
JOBS=8 bash build.sh work/tools
```

If Boost, CMPH, bzip2 and xz share a custom prefix, use the following build command instead. Keep these variables in the environment for subsequent builds and decoding. Adjust the library directory for installations using `lib64`.

```bash
prefix=/path/to/prefix
export CMPH_ROOT="$prefix" BOOST_ROOT="$prefix"
export CPATH="$prefix/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$prefix/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
JOBS=8 bash build.sh work/tools --with-boost="$BOOST_ROOT"
```

For separate locations, point `CMPH_ROOT` and `BOOST_ROOT` to their respective prefixes and include each dependency's headers and libraries in the search paths. The native Makefile also accepts `CPPFLAGS` and `LDFLAGS`.

## Train from public text

[The pinned WMT14 release](https://huggingface.co/datasets/wmt/wmt14/tree/b199e406369ec1b7634206d3ded5ba45de2fe696/de-en) has 4,508,785 training rows. `data.py` checks the three training shards and both raw exports, selects English as source, and replaces embedded line breaks with spaces. It reserves every thousandth pair starting at zero-based row 1 for the selector. It excludes matching normalized sources or targets from decoder training. Development and test data play no part in this fit.

The example uses every fiftieth row for the decoder. Set `--stride 1` for the full eligible training pool. Both choices download all training shards. The full run requires substantially more time and temporary disk. To reuse previously downloaded raw text pass `--raw work/data/raw` to `data.py`. Use a fresh model directory when changing the decoder.

```bash
set -euo pipefail
export TOP_K=40
python data.py work/data --stride 50
JOBS=10 bash moses.sh train work/model work/data/bitext
export JOBS=20
bash moses.sh decode work/model work/data/fit.en work/fit-list
python prepare.py fit work/data/fit.en work/fit work/fit-list --answers work/data/fit.de --jobs 12
python run.py --workers 5 fit work/fit work/selector.json
```

The fit trains five regressors in parallel with one OpenMP thread each. Multiple threads inside a regressor can change the last bits of the exported leaf values, even when translations match. Keep the single-thread setting when comparing model files on the same platform.

Moses normalizes punctuation, tokenizes, truecases and filters the bitext. The script aligns both directions with fast_align and symmetrizes them using grow-diag-final-and. It estimates a modified Kneser–Ney German 5-gram model, extracts phrases of up to five words and trains bidirectional monotone, swap and discontinuous reordering. It keeps the generated Moses feature weights. Set `LM_MEMORY` to change the default 1 GiB KenLM sorting budget. The native tools write intermediate files under the model directory and record absolute paths in the generated decoder configuration. Keep the model in place.

To add your own German training text to the language model, provide it as the last argument in a separate build, for example `JOBS=10 bash moses.sh train work/extra work/data/bitext news.de`. This leaves the parallel alignments unchanged. If combining the two searches, decode each source file with each model, use distinct list prefixes, and supply both prefixes to each `prepare.py` command. Neither public run used extra text.

## Translate and evaluate

```bash
val=$(python evaluate.py source validation)
bash moses.sh decode work/model "$val" work/val-list
python prepare.py validation "$val" work/val work/val-list --jobs 12
python run.py --workers 5 translate work/val work/selector.json work/val.de --split validation
python evaluate.py score validation --hyp work/val.de
python evaluate.py score validation --hyp work/val/draft.de
```

For a new English file use `input` in place of `validation` in preparation and translation, with new output paths. Each line is a sentence. Multiple list prefixes can follow the output folder in `prepare.py`. They must cover the same sentences in the same order. The selector processes a whole file at once, so partitioning the file can change its decisions.

### Reproduce the public five-search result

The published five-search and expanded runs admitted some proposals that delete the first word of a hyphenated compound and join the preceding word to its suffix. For example, deleting `alt` in `ein alt-neu` produces `ein-neu`. Both replay recipes pass `--historical-compounds` to `propose.py` to reproduce those candidate lists. For new experiments omit the flag to reject such deletions. Regenerate the lists for both fitting and translation.

After the stride-50 commands above, keep the compact model and both n-best lists. The following builds 18 native targets and runs the same expanded feature and decision code used in the monitored replay. It uses the first search plus distortion limits 0, 2, 4 and 8. It uses the German training side before and after cleaning as the two domain inputs. This example also uses the compact drafts for fitting and translation. Allow tens of GiB of memory and temporary disk.

```bash
make -j8 -f native/Makefile
python -m unittest -v
JOBS=12 bash five.sh
python evaluate.py score validation --hyp work/five/validation.de
```

The measured result is **11.9217 Tensor2Tensor BLEU** on all 3,000 validation sentences. The complete scoring JSON includes the output digest. See [the reconstruction guide](UPSTREAM.md) to substitute your own bilingual data, trained German models and search lists.

### Optional compact test command

Use the following commands only for an intended test evaluation after fixing the compact system.

```bash
test_en=$(python evaluate.py source test --final-eval)
bash moses.sh decode work/model "$test_en" work/test-list
python prepare.py test "$test_en" work/test work/test-list --jobs 12 --final-eval
python run.py --workers 5 translate work/test work/selector.json work/test.de --split test --final-eval
python evaluate.py score test --hyp work/test.de --final-eval
```

## Method and evaluation details

The [menu builder](prepare.py) proposes replacements on matching English spans. The [learner](cautious.py) prices each clipped 1–4 gram match inversely to the number of training draft matches at that order. A site fixes the sentence, start, number of removed tokens and number of inserted tokens. If the best observed utility at the site is *b* and a particular replacement has utility *u*, the potential is max(*b*, 0), the unavoidable cost is max(−*b*, 0) and the wording regret is *b − u*. Two additional models predict positive and negative utility directly.

Each model fits the fraction of physically available credit with Poisson regression trees. The system uses the lower of the two utility predictions. A [dynamic program](balance.py) maximizes additive utility while allowing at most one edit per sentence and keeping total output length constant. The objective approximates corpus BLEU. [FORMAT.md](FORMAT.md) describes support for repeated n-grams, composition of edits and the exact feature layouts.

[The scorer](evaluate.py) takes detokenized German with one LF-terminated UTF-8 line per input. It checks line counts, hashes the fixed output, checks the reference digests and reports each metric signature.

* The headline metric follows the Tensor2Tensor [`get_ende_bleu.sh` convention](https://github.com/tensorflow/tensor2tensor/blob/master/tensor2tensor/utils/get_ende_bleu.sh) with case preserved, Unicode punctuation replacement, historical Moses tokenization, compound splitting and unsmoothed corpus BLEU. It checks against Moses `multi-bleu.perl` at two-decimal precision. It uses the [released tokenized references](https://ufallab.ms.mff.cuni.cz/~popel/replicate-attention-is-all-you-need-bleu.tar.gz). This is distinct from `bleu_hook.py`.
* SacreBLEU 2.5.1 supplies the raw `wmt13` and `wmt14/full` data and computes case-sensitive 13a BLEU and character-only chrF2. The full 2014 split differs from the 2,737-line `wmt14` subset. The Fairseq-style column tokenizes both raw sides with the newer Moses scripts and applies the [compound split](https://github.com/facebookresearch/fairseq/blob/main/scripts/compound_split_bleu.sh).

## Data and software terms

The code distribution excludes corpora and downloaded scoring scripts. Trained weights, machine translations and derived features are available in the separate checkpoint. Users obtain the data directly from the providers and should check the applicable terms. The build retains the upstream licenses in the downloaded trees, including [fast_align's Apache 2.0 license](https://github.com/clab/fast_align/blob/cab1e9aac8d3bb02ff5ae58218d8d225a039fa11/LICENSE.txt) and [Moses's COPYING file](https://github.com/moses-smt/mosesdecoder/blob/08e782040189e0abb3b43a4ec9245e6179e39eca/COPYING). The scoring scripts are downloaded unchanged and verified by digest. Both public examples use only the public bitext for training. The expanded reconstruction can build a seed-controlled copy of [eflomal](https://github.com/robertostling/eflomal/tree/1fe2a43e3667fb2461736ddb48783ab0cf98a171) in the working directory. Its source and license remain in that checkout. The optional SRILM route requires a separately obtained installation.

## Candidate history

[Download the 18,050 score records](candidate_scores.csv). The project’s historical Tensor2Tensor ledgers supply 14,791 records. Four Edinburgh pilots and the two public recipes above add six full validation results. The remaining rows come from the development logs. The key is `track`, `phase`, `candidate_id`. We merged duplicate reports of one measurement and retained distinct variants, repeated controls and ties. `earlier` covers mixed training budgets, `parallel` uses only the reconstructed parallel data, `expanded` permits additional text and `public` identifies the stride-50 recipes.

All rows use the Tensor2Tensor scorer above. Filter by `evaluation` before comparing scores.

* `monitored_test` has 12,978 pairs of `validation_bleu` (3,000 newstest2013 sentences) and `test_bleu` (3,003 newstest2014 sentences). Another 1,792 rows are `validation_only`. Exclude the 27 `test_design` rows on the `test-fit` track from generalization comparisons because this phase included fitting on test references.
* `screen_384` gives 3,177 sampling-weighted validation estimates in `screen_estimate`. `subset_2495` gives 76 measured development scores in `subset_bleu`. Neither fills the full-score columns.

Two suffixes distinguish validation protocols on the same 3,000 sentences. `/deployed` scores one configuration on data that may have informed its weights. `/held_documents` pools predictions across five folds, with the relevant weight fit excluding each predicted document. Repeated design decisions used these documents.

Of the 27 early `test_design` rows, 19 used weights fitted on test references. Later fits restarted from earlier models. We found no evidence that those fitted weights or reference labels carried over. Code, ideas and feedback from test results did influence later work.

The headline 24.3702 is the highest test BLEU among all 12,978 monitored pairs. Among 1,551 expanded pairs, 339 scored higher on validation than the selected system (21.7962). Selecting by validation alone in that track would give 21.9281 validation and 24.3389 test BLEU.

`active_hours` counts wall-clock hours from the first project work session, excluding breaks and counting concurrent work once. Times use the first recorded score commit, the later commit for pairs, or the logged screen time. Batches share a timestamp. Blanks mark unavailable or inapplicable values. For 155 pairs no timing evidence was available. The last timed entry is at 297.40949 hours.

## Codex usage during development

We counted project responses from the start of development through
**2026-12-17 02:26:27.228 UTC**, inclusive. This is the earliest recorded
check showing that the scorer had finished computing both Cautious scores
(`dual-regret-expanded-cautious`, 21.7962 validation and 24.3702 monitored
test BLEU). The scorer had reached paired comparisons. This gives an
upper bound on when the scores were available.

One translation thread recorded usage, including unsuccessful experiments
and 511 context compactions. Eight linked automatic reviews recorded no usage.
Later research and work on this release are excluded.

| Model | Responses | Input | Cache reads | Cache writes | Output | Reasoning | Total tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpt-6.2-astra` | 38,408 | 5,911,834,554 | 5,830,906,144 | 64,261,999 | 28,143,486 | 8,496,281 | 5,939,978,040 |
| `gpt-6.3-astra` | 39,726 | 5,740,119,776 | 5,698,139,744 | 40,749,275 | 14,097,571 | 2,988,260 | 5,754,217,347 |
| Total | 78,134 | 11,651,954,330 | 11,529,045,888 | 105,011,274 | 42,241,057 | 11,484,541 | 11,694,195,387 |

Input includes cache reads and writes. Output includes reasoning.
See [development costs](../USAGE.md) for the counting method and
API-equivalent prices.
