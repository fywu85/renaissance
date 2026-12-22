# Replay or refit the expanded checkpoint

Use the Python and Perl installation in [README.md](README.md). Run in this directory with the checkpoint unpacked so `$r/selector.json` exists. [checkpoint.json](checkpoint.json) lists the byte count and SHA-256 of each file in the download. These digests cover the actual compressed files. The [reference digests](reference.json) instead check intermediate production files, with gzip streams decompressed. Only the packaging of the selector arrays changed to reduce download size.

From the repository root, download into a single directory. The first command gets everything needed for the selector. The second adds the two earlier decision branches described below. The optional third download supplies the [native searches and feature models](DECODERS.md). All three use different relative filenames.

```bash
python checkpoints.py wmt14en2de wmt14en2de/work/checkpoint --gh
cd wmt14en2de
```

For the optional sections, run the corresponding download from the **repository root** before returning to `wmt14en2de`.

```bash
# Ensemble, 4,400,215,205 bytes
python checkpoints.py wmt14en2de-ensemble wmt14en2de/work/checkpoint --gh
# Decoders and evidence models, 91,354,908,808 bytes
python checkpoints.py wmt14en2de-decoders wmt14en2de/work/checkpoint --gh
```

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

## Regenerate the draft and incumbent

The optional [ensemble download](ensemble.json) adds 26 files (4,400,215,205 bytes). Start from the 4,851 earlier-news training cases and two unlabeled evaluation batches. To check and apply the trained upstream models and then run the final selector, use fresh output directories.

```bash
python bundles.py "$r" ensemble --split fit
python ensemble.py "$r" validation work/ens-val --finish --workers 5
python ensemble.py "$r" test work/ens-test --finish --workers 5 --final-eval
```

To refit all ten upstream models, run the following after the selector refit above. Each fit uses one CPU thread. To train in separate jobs, pass one of `--stage placement`, `--stage exchanges`, `--stage paths`, `--stage survival` or `--stage restoration` to the first command.

```bash
python ensemble.py "$r" fit work/refit-ensemble
python ensemble.py "$r" validation work/new-val --models work/refit-ensemble \
    --finish --workers 5 --selector work/refit.json
python ensemble.py "$r" test work/new-test --models work/refit-ensemble \
    --finish --workers 5 --selector work/refit.json --final-eval
```

The four arrays per split contain measured options, masks, column names and sentence offsets. Only `fit` has clipped match-count differences and baseline counts. The two inference splits supply one compressed German menu per array. Each line starts with the preceding system's translation and then lists the alternatives in array order. [views.json](views.json) selects columns for the different trees.

* Placement uses a weighted classifier on the short edits. Exchanges and paths learn complementary changes of opposite sign using [paired.py](paired.py). A candidate must do well under the least favorable of several models. The last stage prunes dominated English/German evidence pairs within a sentence and width. The three decisions produce `placement.de`, `exchanges.de` and the draft `paths.de`.
* A separate branch requires three classifiers to support a replacement. It then prices one-word length changes with a regressor. These steps create `survival.de` and the incumbent `restoration.de`. [balance.py](balance.py) solves the exact length constraint at each stage.
* The command checks all five translations against their production hashes. To check an existing output folder separately, use `python verify.py decisions work/ens-val --split validation`. With `--finish` it gives the regenerated incumbent and the matching selector measurements to Cautious. The final translation is `cautious.de`. The cached measurements already incorporate the verified draft. For fresh measurements use [UPSTREAM.md](UPSTREAM.md).

Both the exported forests and independently refitted forests reproduced all five intermediate files on both splits byte for byte. This check begins at the measured menus. The initial translations in those menus and the earlier proposal measurements are inputs to these fits. The commands do not derive them from decoder scores alone.

## Rebuild from rankings

This route regenerates the Cautious training set, labels and predictions **without reading the selector feature download**. It needs all three bundles, the first three parallel training archives and `dev.tgz` from [the archive table](UPSTREAM.md#1-bilingual-evidence). Put the archives in `work/archives`, or download them with `python archives.py work/archives evidence earlier --download` under the providers' terms. Use the [installation](README.md#install) including `bash build.sh work/tools`. For a custom Boost installation, set `BOOST_ROOT` before building and keep its library directory on `LD_LIBRARY_PATH` as described in the installation notes. The rebuild checks the scoring programs and uses `ldd` when available to detect missing shared libraries before starting a full fit.

The ensemble starts with measured menus. Five ranked lists and the resulting draft are inputs to the feature builder.

```bash
set -euo pipefail
export JOBS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
r=work/checkpoint
p=work/rebuild
mkdir -p "$p"
make -j"$JOBS" -f native/Makefile
python bundles.py "$r" decoders
python earlier.py work/archives/dev.tgz "$p/earlier"
python corpus.py work/archives "$p/bitext" --jobs "$JOBS"
python align.py "$p/bitext"
bash restore_evidence.sh "$r" "$p/bitext" "$p/models"
python rebuild.py "$r" fit "$p" --jobs "$JOBS"
python rebuild.py "$r" validation "$p" --jobs "$JOBS"
python rebuild.py "$r" test "$p" --jobs "$JOBS" --final-eval
```

The bitext preparation reserves the earlier ranking sample. [restore_evidence.sh](restore_evidence.sh) recreates the sentence indexes, bilingual projections and occurrence catalog that could expose original text. It links the published parameters without modifying them, then checks all 37 model files. To estimate those parameters yourself, use [UPSTREAM.md](UPSTREAM.md#1-bilingual-evidence) sections 1 and 2 in place of the restore step.

[rebuild.py](rebuild.py) saves the fitted models in `$p/trained`, decisions in `$p/decisions/SPLIT`, rankings in `$p/inputs/SPLIT`, selector measurements in `$p/batch/SPLIT` and outputs in `$p/SPLIT.de`. For a lower-cost check, skip the fit command and add `--published` to the validation and test commands. That option still regenerates the measurements. Each stage checks the corresponding digests in [reference.json](reference.json). The final step compares the generated output hash before scoring.

**Verification from archived rankings.** We ran the stages separately using the refitted ensemble, the restored evidence and the five ranked lists. All 12 training files and all 11 files on each evaluation split matched [the production hashes](reference.json), including the training labels and the three full measurement matrices. Translating these rebuilt batches with the refitted selector reproduced both output hashes, with 17 edits on validation and seven on the monitored test.

Use `--stage ensemble` (fit only), `--stage inputs`, `--stage measure`, then `--stage finish` to split these commands into smaller jobs. Inputs and batches require fresh output directories. The input stage runs the two ensemble branches at inference. To use newly decoded matching lists, pass `--rankings DIRECTORY` produced by the [recorded search recipe](DECODERS.md#compare-the-original-searches). The check compares every translation and posterior mass before generating selector features.
