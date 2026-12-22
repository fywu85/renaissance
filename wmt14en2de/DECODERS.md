# Build and run the five searches

For the **recorded translations and scores** start with [the checkpoint](CHECKPOINT.md). It includes the actual ranked translations. This page explains how to generate rankings, fit the decoders and check what can be reproduced at each stage.

## What to download

Use one root for all three bundles. The decoder download adds [66 files](decoders.json). It is optional for the 21.7962 validation and 24.3702 monitored-test checks. From the repository root run

```bash
python checkpoints.py wmt14en2de wmt14en2de/work/checkpoint --gh
python checkpoints.py wmt14en2de-ensemble wmt14en2de/work/checkpoint --gh
python checkpoints.py wmt14en2de-decoders wmt14en2de/work/checkpoint --gh
cd wmt14en2de
```

Use the [Python and system dependencies](README.md#install) and a path without spaces. The commands below assume Linux x86-64, GNU tools, Bash and the project directory as the working directory. The seeded alignment build targets x86-64-v3. Use fresh output directories. Keep the original downloads separate from any new fits.

```bash
set -euo pipefail
export JOBS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
r=work/checkpoint
new=work/refitted
mkdir -p work/archives
python bundles.py "$r" decoders
```

The three downloads together require about 97 GB. The largest individual decoder file occupies 15.41 GB. Estimation on millions of pairs also writes large sort runs, text tables, language model counts and temporary indexes. Allow several hundred GB of additional working space and run the training stages in sequence. The memory settings below apply to individual sorts or language model fits. They do not cap total process memory. A complete fresh fit on all corpora has no measured peak here.

| Search | Fitted objects | Production search |
| --- | --- | --- |
| Factored | 2014 phrase table, reordering, two truecasers, word classes, mixed word and class models, POS and inflection models, three operation models | One transferred and six donor weight vectors. Stack and cube limit 5,000. Up to 200 pooled strings |
| Forward | Phrase table, hierarchical lexical reordering, word and class operation models, class and word language models | Cube limit 5,000, minimum Bayes risk (MBR), up to 200 |
| Reverse | Reversed bitext and links, phrase table, common phrase cache, orientation, operation, class and backward word models | Cube limit 400, up to 64 |
| Chart | Hierarchical grammar and glue rules, two class models and within-class emissions | Rule limit 128, cube limit 400, up to 64 |
| Pieces | Joint segmentation, subword alignment, phrase and orientation tables, piece model | Cube limit 1,200, MBR, up to 128 |

The four later systems tune with the bilingual German models in `decoders/parallel`. The recorded expanded search replaced those three word or piece models with [separately licensed newswire models](#licensed-newswire-models). The download includes the WMT-trained models for immediate use in their place. This changes the rankings. The factored model's `parallel-German.klm` is the mixed WMT news model despite its historical filename. The download stores it once. [restore_evidence.sh](restore_evidence.sh) also uses it as `news.klm`.

## Toolchains

Build the four later searches first. This also supplies the host build driver for the earlier tools.

```bash
bash build.sh work/tools
bash decoder/build.sh work/tools
make -j"$JOBS" -f native/Makefile
NATIVE=work/native python -m unittest -v
```

[build.sh](build.sh) pins fast_align and Moses including KenLM. [decoder/build.sh](decoder/build.sh) applies [the changes](decoder/patch.py) to a separate archive of that Moses revision. These add mapped class language models, within-class lexical scores, class operation scores, the orientation extractor and the common phrase exporter. The patch also gives each dictionary its own cache and restores the backoff condition used by the reverse decoder. It obtains fastBPE 0.1.0 by digest.

For the **factored** system, install `curl`, `xz-utils`, `dpkg` and `util-linux`. Run as an ordinary user on a Linux host permitting unprivileged user, mount and network namespaces. Use a local filesystem supporting executable files and symlinks.

```bash
bash decoder/period.sh work/tools
bash decoder/legacy.sh work/tools
```

[period.sh](decoder/period.sh) builds GIZA++, mkcls, symal and March 2014 training tools. [legacy.sh](decoder/legacy.sh) builds the static decoder, compact lexical table compiler and native MIRA programs using GCC 4.4.5, Boost 1.52 and CMPH 0.9 in an isolated Debian Squeeze tree. It reads only [pinned downloads](decoder/legacy.downloads). You can put these archives in `work/tools/legacy/archives/` in advance. Only the build runs inside the namespace. Logs are under `work/tools/legacy/root/build/`. The compact reordering model requires compatible CMPH serialization. Keep the two Moses builds separate.

**English tagger for factored input.** Obtain Adwait Ratnaparkhi's original [MXPOST](https://sites.google.com/site/adwaitratnaparkhi/publications) 1.0 `jmx.tar.gz` with the English `tagger.project`, under its terms, and a Java 8 runtime. Set `MXPOST_JAVA` to the absolute Java executable. The command below assumes Java 8 is on PATH.

```bash
export MXPOST_JAVA=$(command -v java)
python -m decoder.factors --mxpost work/archives/jmx.tar.gz
```

**German tagger for factored training only.** Supply the original [Stuttgart LoPar](https://www.ims.uni-stuttgart.de/en/research/resources/tools/lopar/) 3.0 Linux distribution and the newspaper grammar. [factors.py](decoder/factors.py) checks the archive digests and extracts the required files. A fresh factored fit also needs licensed SRILM `ngram-count` and `ngram` on PATH. The recorded word mixtures used 1.7.0-lite and 1.6.0 respectively. These tools and taggers are separate prerequisites. MXPOST uses a statistical maximum-entropy model. Neither tagger is neural.

```bash
python -m decoder.factors --lopar work/archives/lopar-3.0.linux.tar.gz \
    work/archives/German-Chunker.tar.gz
```

## Translate new sentences

Use nonblank UTF-8 English sentences, one per line. Each invocation requires a new output directory. To exercise the forward decoder alone without the period build or taggers, add `--family forward`. Omit that flag to produce all five lists.

```bash
printf '%s\n' 'The committee met on Tuesday.' 'The children found a book.' > work/input.en
python search.py "$r" custom work/input.en work/lists
```

[search.py](search.py) writes `printed.jsonl.gz` and `mass.jsonl.gz`. Their rows contain the interning anchor and five ranked lists, and five parallel mass vectors respectively. The factored list has no posterior vector. For the other four the code converts native scores to normalized mass. It adds the masses of segmentations with identical surface forms. [factored.py](decoder/factored.py) rescores the donor lists under common weights, checks native totals including unknown-word penalties, fixes the leading production path and pools duplicate spellings. Native logs and derivations are temporary.

To generate the full selector measurements on fresh text, first build `work/rebuild/models` as in [Rebuild from rankings](CHECKPOINT.md#rebuild-from-rankings), through `restore_evidence.sh`. Then run

```bash
python rebuild.py "$r" input work/fresh --published --models work/rebuild/models \
    --source work/input.en --rankings work/lists
```

The result is `work/fresh/input.de`. This route uses the first factored prediction as the starting translation and the five lists for votes. Supply `--draft FILE` and optionally `--prior FILE` to work from other German machine translations in the same order. Historical ensemble menus are specific to the recorded sentences. The fresh route has no claimed benchmark score.

## Original data archives

[archives.py](archives.py) lists the 16 training and overlap-filter archives, with source URLs and pinned digests. Under the providers' terms, use the following command to obtain all missing releases via curl. Without `--download` the command checks existing files offline. An unexpected hash stops the command without replacing an existing file.

```bash
python archives.py work/archives evidence earlier period news --download
```

The groups are independent. `evidence` provides the three archives used by the four later searches and the feature estimators. `earlier` supplies WMT14 `dev.tgz`. The `period` group adds two older parallel releases that share the Common Crawl archive with `evidence`. The `news` group adds nine German streams and the WMT16 overlap archive. This command does not obtain the separate taggers or the licensed Reuters archive.

## Four later searches

Place the first three archives from [the archive table](UPSTREAM.md#1-bilingual-evidence) in `work/archives`. The training order is Europarl v7, Common Crawl then News Commentary v11. `--full` retains 4,500,966 cleaned pairs. The separate evidence models use 4,492,261 of them after withholding a ranking sample. Run the aligner independently on each preparation.

```bash
python corpus.py work/archives work/full --full --jobs "$JOBS"
python align.py work/full
python verify.py full work/full
python train_search.py work/full "$new" --jobs "$JOBS" --memory 3G
python fit_mert.py "$new" work/mert --threads "$JOBS"
```

[train_search.py](train_search.py) accepts `--stage forward`, `reverse`, `pieces`, `chart`, `operations` or `classes`. Run in that order. Check a group independently with `python bundles.py "$new" decoders --part classes` or select another group listed by `--help`. The word systems use seeded eflomal links. Reverse training mirrors both word streams and alignment positions. The piece system learns 32,000 joint merges and runs fast_align in both directions for five iterations. The phrase systems use spans up to five words. The hierarchical grammar permits two holes and spans up to ten words. The surface and operation models use five-grams. [classes.py](decoder/classes.py) builds German class six-grams, emissions and mappings for bilingual class operations.

[fit_mert.py](fit_mert.py) reruns native MERT on all 3,000 newstest2013 pairs, starting with the [recorded initial coefficients](decoder/initial.json). These include warm starts from earlier systems. It transforms only the translation field of each 100-best entry into historical scoring tokens, then selects the pass with highest first-choice corpus BLEU. The original selections were passes **1, 6, 2 and 6** for forward, reverse, chart and pieces. Omit `--threads` to use the original 32, 18, 20 and 16 threads. Use `--family NAME` to tune a single search. Add `--check-weights` to require equality with the published coefficients. Supply `--mert work/mert` to `search.py` for new fits.

## German training streams

The factored phrase search and the bilingual evidence models use German language models estimated on the WMT14 releases. For the bilingual preparation also obtain `training-parallel-europarl-v7.tgz`, `training-parallel-nc-v9.tgz` and `dev.tgz` from [the archive table](UPSTREAM.md#1-bilingual-evidence). This is a separate 4,458,470-pair preparation with truecasing, 565 earlier exclusions and a different News Commentary release.

Under the providers' terms, save the following additional inputs in `work/archives`. [WMT14's catalog](https://www.statmt.org/wmt14/translation-task.html) identifies the monolingual releases. [domain_extra.py](domain_extra.py) checks original archive hashes.

| File | Source |
| --- | --- |
| `news.YEAR.de.shuffled.gz` | [German News Crawl](https://www.statmt.org/wmt14/training-monolingual-news-crawl/news.2007.de.shuffled.gz), using each year 2007 through 2013 in place of 2007 |
| `europarl-v7.de.gz` | [German Europarl](https://www.statmt.org/wmt14/training-monolingual-europarl-v7/europarl-v7.de.gz) |
| `training-monolingual-nc-v9.tgz` | [German News Commentary](https://www.statmt.org/wmt14/training-monolingual-nc-v9.tgz), member `training/news-commentary-v8.de` |
| `dev16.tgz` | [WMT16 development archive](https://data.statmt.org/wmt16/translation-task/dev.tgz), used for overlap rejection |

```bash
python earlier.py work/archives/dev.tgz work/earlier
python domain_text.py work/archives work/domains --bilingual
python verify.py period work/domains
python exclusions.py work/reserved --exclude-overlap
python domain_extra.py work/archives work/domains work/earlier/tune.de \
    work/archives/dev16.tgz work/reserved
python verify.py domains work/domains
bash domains.sh estimate work/domains work/components
bash domains.sh mix work/components work/mixtures
bash domains.sh pack work/mixtures work/probing
```

[exclusions.py](exclusions.py) retrieves protected German text locally via SacreBLEU and [WMT24++](https://huggingface.co/datasets/google/wmt24pp/tree/fd7405c06494bc66a57b25f55d217a72f96e60dc). It filters bad WMT24++ sources and checks all five file digests. [news_models.py](news_models.py) also reconstructs the earlier 13,014-line filter stream from the WMT16 archive. These references are used **only to reject overlaps** with training data by normalized sentence digest and 12-word windows. They do not enter any model, feature or score in this step. The separate tuning inputs are the 13,071 WMT14 archive pairs from 2008–12. See [domain scores](UPSTREAM.md#2-german-domain-scores) for stream sizes, deduplication, interpolation and alternatives with existing models.

## Factored training and tuning

```bash
python train_factored.py work/domains work/probing/news.klm work/estimates "$new" \
    --jobs "$JOBS" --memory 2G
python fit_mira.py "$new" work/earlier work/mira --workers 1
python verify.py mira work/mira
```

[train_factored.py](train_factored.py) runs eight stages. For incremental execution specify one `--stage` per invocation, in order.

1. `align` runs bidirectional GIZA++ through Model 4, mkcls and grow-diag-final-and.
2. `annotate` tags the English and original-cased German tokens. It combines surface forms and separate class identifiers with English POS, German POS and inflection.
3. `phrases` estimates Good–Turing scores, sparse count bins and domain indicators. It drops entries below 0.0001 in the first score, packs a binary table, then converts the class vocabulary to numerical decoder factors.
4. `reorder` estimates hierarchical bidirectional MSLR on unfactored words. It packs the compact table with CMPH 0.9.
5. `operations` fits operation five-grams on words, word classes and POS-to-inflection sequences.
6. `grammar` estimates German POS and inflection seven-grams on the News Commentary part.
7. `classes` estimates four German class models and applies the recorded mixture. The class and word mixture coefficients are fixed.
8. `assemble` links the estimators, truecasers and supplied language model. Keep these files in place when using the refit.

[fit_mira.py](fit_mira.py) prepares the 13,071 earlier news pairs, fits two batch-MIRA models and extracts the weights. Use `--stage prepare`, `full`, `reduced` or `extract` to separate these steps. The native tuner uses 100-best lists, 1,000 cube pops, C = 0.01, seed 2014 and 60 inner passes. The recipe retains the outer passes needed by the searches. The reduced model omits ClassLM and ClassOSM. Its third pass receives just those two coefficients from full pass five. The other donors are full passes 5, 1, 2, 3, 4 and 7. Fit-time lists use the rounded weights actually sent by the driver. Production uses the unrounded coefficients. The original used 32 decoder processes. Additional workers cost RAM. To check all transferred and donor weights use `--check-weights` at extraction.

Use `--weights work/mira/weights.json` with `search.py` to replace the original factored weights. For the earlier fit lists also provide `--mira work/mira/full/run`. That path reads the training-time lists in original segment order using `work/earlier/indices.txt`. A new decode of the same training sources uses different search settings.

## Licensed newswire models

This optional step requires authorized monthly Reuters MRN_STORY exports. It is needed for the four original expanded **searches**. The released ranks let you refit and verify the recorded ensemble and selector without access to the stories. Neither the stories nor the three resulting language models are included.

Set `STORIES` to the export directory. It must contain `YYYY/News.RTRS.YYYYMM.0214.txt` for January 1996 through December 2012. The expected layout is the JSON release header on the first line, one story record per subsequent line with a `data` object, and the closing array and object delimiters. Use the `work/full` preparation above, the `work/reserved` exclusions and the WMT16 archive.

```bash
python news_models.py work/full/clean.de work/wire prepare "$STORIES" \
    work/archives/dev16.tgz work/reserved
python news_models.py work/full/clean.de work/wire train \
    "$r/decoders/phrase-subwords/joint.codes" work/news --original
```

The three screened streams in order are `2012.de`, `2009-2011.de` and `1996-2008.de`. The code checks German, provider, date, publication status, MIME type, story overlap, sentence shape and duplicates. It preserves the original year-specific treatment of story IDs and tokenization. The 247,602,939 added tokens and 107,263,977 bilingual German tokens feed forward, backward and joint-piece five-grams. If you have the screened streams, start at `train`. Use `--only words`, `--only backward` or `--only pieces` to build one at a time. `--original` checks the inputs and all generated binaries against [their recorded hashes](decoder/expanded.json). For a new segmentation substitute `$new` for `$r` and omit this flag.

## Compare the original searches

Use the released models, the three verified newswire models and both toolchains. The following validation check reads only four English sentences and compares every rank and mass with the released lists. The factored system loads large models seven times even for this check. We verified all five families separately on this prefix. The 800 factored, 663 forward, 204 reverse, 64 chart and 512 piece entries matched the archive in order, including every available posterior mass vector.

```bash
val=$(python evaluate.py source validation)
head -n 4 "$val" > work/four.en
python search.py "$r" custom work/four.en work/four --news work/news --require-original-news
python compare_search.py "$r" validation work/four --prefix 4
```

For a complete comparison use whole splits. The fit command requires the earlier MIRA lists. The test commands are for the **monitored** evaluation only.

```bash
common=(--news work/news --require-original-news)
python search.py "$r" fit work/earlier/input.en work/ranked-fit "${common[@]}" \
    --mira work/mira/full/run --anchor "$r/search/fit/printed.jsonl.gz"
python compare_search.py "$r" fit work/ranked-fit
python search.py "$r" validation "$val" work/ranked-val "${common[@]}" \
    --anchor "$r/search/validation/printed.jsonl.gz"
python compare_search.py "$r" validation work/ranked-val
test_en=$(python evaluate.py source test --final-eval)
python search.py "$r" test "$test_en" work/ranked-test "${common[@]}" \
    --anchor "$r/search/test/printed.jsonl.gz" --final-eval
python compare_search.py "$r" test work/ranked-test --final-eval
```

[compare_search.py](compare_search.py) checks the lists and mass vectors in native order, independently of the earlier anchor. To check a single search add the same `--family NAME` to the search and comparison commands. For the full selector rebuild, `--anchor` restores the **first string only** from each archived row for the historical vocabulary and interning order. It has no rank vote of its own and plays no part in any native search. [rebuild.py](rebuild.py) verifies the complete serialized input including this field. To compare retrained searches use `$new` as the first argument to `search.py` and pass both sets of newly tuned weights.

## Reproduction limits

* **Score verification.** The two smaller downloads include the training matrices, the five search outputs, four upstream sets of measured alternatives per split, and the model parameters for ten ensemble and five selector fits. Both the exported and refitted models reproduced the recorded 21.7962 validation and 24.3702 monitored-test translations. [CHECKPOINT.md](CHECKPOINT.md) gives the checks.
* **Intermediate inputs.** The historical menus contain earlier machine translations and precomputed alternatives. The training drafts, interning anchors and initial menu measurements remain checkpoint inputs. This package does not recreate every earlier decision used to construct them for arbitrary sources. It can refit the models on those measurements, generate the inference drafts and incumbents, and recompute the selector features from them and the rankings.
* **Full-scale data checks.** All 16 public archive hashes passed on the original local copies. Both 4,458,470-line historical training streams, both truecasers and the three German subcorpora matched the original digests. Retraining all ten word-class resources on the 4,500,966-pair preparation reproduced 2,024,696,900 bytes exactly, including the class operation model. Rebuilding the omitted bilingual indexes and linking the published parameters verified all 37 evidence files.
* **Native checks.** Clean builds of the two toolchains passed. All six later training stages ran on 6,000 aligned pairs. All eight factored stages ran on 2,560 pairs with small language-model inputs. All five fitted searches decoded new sentences. We exercised MERT and both MIRA variants on small samples. The full set of 13,071 prepared tuning pairs matched the original tagged and tokenized inputs. We also reproduced all four selected MERT weight sets from the original validation pass files and the six donor sets and 70 transferred coefficients from the two original MIRA runs. Pooling those original tuning lists reproduced 361,456 factored entries across all 4,851 earlier-news cases.
* **Newswire.** January 2012, April 2011 and January 1996 were reprocessed from raw exports. All three months matched their recorded intermediate text files. The full forward, backward and piece models all matched their binary digests when refitted from the three prepared German streams (4,932,115,582 bytes in total). With these refits, the four later searches reproduced all 1,694 ranked entries and mass vectors for the first four earlier-news training sentences.
* **Remaining dependencies.** Full-size decoder estimation, all 17 years of raw story filtering and the complete large SRILM mixture fit were not rerun together for this release. The native configurations retain learned starting weights and mixture coefficients. Native tie order, GIZA training, library versions and corpus revisions can change outputs. Use the archived ranks and stage checks for the recorded results.
