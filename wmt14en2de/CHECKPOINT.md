# Replay or refit the expanded checkpoint

Use the Python and Perl installation in [README.md](README.md). Run in this directory with the checkpoint unpacked so `$r/selector.json` exists. [checkpoint.json](checkpoint.json) lists the byte count and SHA-256 of each file in the download. These digests cover the actual compressed files. The [reference digests](reference.json) instead check intermediate production files, with gzip streams decompressed. Only the packaging of the selector arrays changed to reduce download size.

## Recompute the selected translations

```bash
set -euo pipefail
r=work/checkpoint
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python release.py "$r" validation --check-only --verify-search
python release.py "$r" validation --workers 5 --output work/check-val.de
python release.py "$r" test --workers 5 --output work/check-test.de --final-eval
```

The first check works offline. A first translation needs the two scoring tokenizers and punctuation scripts pinned by [evaluate.py](evaluate.py). A first score also fetches the benchmark references from the original providers. Use `--skip-score` for translation and an exact output check without retrieving references. Use a fresh output filename for each command. Only the last command opens the monitored test.

The model file holds the fitted intercepts, split indices, thresholds, leaf values and length prices of **five 128-tree Poisson regressors**. It was exported from the actual Cautious fit. Loading it executes no serialized code. The predictions depend on all rows of a split through the length allocator. The replay compares the output hash only after making all decisions. [The output digests](FORMAT.md#output-identity) matched for both validation and monitored test, giving **21.7961701289** and **24.3701515705** historical BLEU. The test has informed selection.

## Fit new trees on the original training examples

```bash
python release.py "$r" fit --workers 5 --verify-search --output work/refit.json
python release.py "$r" validation --model work/refit.json --workers 5 --output work/refit-val.de
python release.py "$r" test --model work/refit.json --workers 5 --output work/refit-test.de --final-eval
```

The fit command uses only training features and clipped changes in match counts computed on 4,851 earlier sentences. The two replay commands accept no labels. Use one worker to reduce peak RAM. With five workers we measured about 14.4 GiB for the original fit. Small rounding differences in learned leaf values are possible.

## What is inside

* `selector/fit/features.npz` supplies all 1,825,354 training proposals. The compact arrays retain the measurements actually consumed by each fit. [FORMAT.md](FORMAT.md) specifies each field.
* `selector/{validation,test}/` contains 1,137,011 and 1,105,510 proposals respectively, printable German alternatives in `options.gz` and the incoming machine translations in `prior.de`. These are intermediate predictions. There are no evaluation labels, final choices or reference translations in these inputs. The incoming system already scored 24.3645 on the monitored test.
* `search/{fit,validation,test}/` contains the five actual ranked German lists in `printed.jsonl.gz`, the drafts in `draft.de` and the available posterior masses in `mass.jsonl.gz` in identical line and family order. The first system has an empty mass vector. The final proposal stage uses ranks. Counts of ranked entries including repeated votes are 2,085,821, 1,617,882 and 1,678,178.

To remeasure proposals starting from the published translations, use [UPSTREAM.md](UPSTREAM.md) with the checkpoint's `search` directory and use `selector/SPLIT/prior.de` as the corresponding incumbent. You will need the source sentences and training resources for this earlier starting point. The checkpoint replay above works directly on prediction batches. Translating new English sentences requires upstream search and feature generation.
