# ImageNet-1K with Fisher vectors + patch kernels

The classifier predicts five WordNet synsets from one photograph. Linear
SVMs on Fisher vectors score the whole image. Patch kernels use learned
distances to compare local appearance across scales. The system also checks
local matches against eight training photographs for each of the twelve
leading classes. A final classifier combines these signals to rank all
1,000 classes.

You can [recount the released predictions](#download-model-parameters-or-just-the-rankings),
[run the frozen classifier](#predict-and-evaluate) or
[train a new model](#train-from-the-original-archives). A small two-channel
example trains on a laptop.

| Frozen model | Split | Top 1 | Top 5 |
| --- | --- | ---: | ---: |
| Fisher vectors + patch kernels | ILSVRC2012 validation, 50,000 images, **validation-tuned** | 32,088 (64.176%) | 41,602 (83.204%) |

The original evaluation used the same frozen parameters for all images.
The model and settings were selected using validation failures and scores.
These figures measure performance on a reused selection set. There is no
competition test result. This system includes methods developed after 2012.

## What you can reproduce

| Inputs you have | What you can run |
| --- | --- |
| Code and dependencies | Offline image-to-ranking tests, including training on generated images |
| A small folder of labeled photos | Train and use the two-channel example below |
| Original devkit and an ordered validation TSV | Recount top 1 and top 5 without any model |
| Original archives, devkit and the included sampling schedule | Rebuild all model components, generate training measurements and evaluate the resulting fit |
| A matching fitted checkpoint and original ImageNet archives | Classify individual JPEGs or the validation split |
| [Compact training measurements](#refit-the-final-classifier) and the frozen class kernel, both in the 184 MB download | Refit and verify all 29 final coefficients |

There are three independent downloads. Obtain the original ImageNet
archives separately under their access terms.

## Install and test

Use Linux x86-64, CPython 3.11.14, a C compiler, GNU Make and a shell. Run commands
from this directory. The [PyTorch CPU wheel](https://pytorch.org/get-started/previous-versions/)
suffices. [VLFeat 0.9.21](https://www.vlfeat.org/download.html) is built locally.
See [the VLFeat license](native/VLFeat-COPYING) for the native code.
The commands use uv to select the tested Python build and install pip. With
a standalone CPython 3.11 installation, `python3.11 -m venv .venv` also works.

```bash
uv venv --python 3.11.14 --seed .venv
. .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
python -m pip install -r requirements.txt
curl -fL https://www.vlfeat.org/download/vlfeat-0.9.21.tar.gz -o vlfeat-0.9.21.tar.gz
python build.py vlfeat-0.9.21.tar.gz
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v
```

The build checks the source archive SHA-256 and the binding checks the library
version. Rebuild on each target platform. The tests require no network or
external data after setup. `python -m unittest -v test_example` generates nine
training JPEGs and three queries, fits and reloads a model and checks every
winner. Other tests cover the devkit row format, ties, gallery statistics,
per-channel normalization, geometric pooling, training exclusions, optimizer
derivatives and export integrity.

For your own small dataset place JPEG or PNG files in `data/small/<class>/`
with at least two classes. Keep query images outside that tree.

```bash
mkdir -p output
python example.py train output/example.npz data/small
python example.py predict output/example.npz data/query.jpg
```

This example uses the same RootSIFT, RGB and improved Fisher operators. It
samples up to 128 sites per image with seed 2012, fits two 16-dimensional
PCAs, appends position and fits eight diagonal Gaussians per channel with
12 EM steps. A 576-dimensional gallery and linear-kernel ridge fit with
penalty 0.1 make this suitable for small datasets. Its dense training solve
scales cubically in image count. The small example has its own weights and
scores.

## Download model parameters or just the rankings

Run these commands from `imagenet12/` after installing the dependencies.
The [release downloader](../checkpoints.py) uses an authenticated GitHub
CLI with `--gh` for private access. Omit that flag for a public repository.
Supply your own licensed ImageNet files as described below.

To check the table, download just the rankings and use the original devkit.
This path needs neither the image archives nor the large checkpoint.

```bash
DATA=/path/to/archives
mkdir -p work
python ../checkpoints.py imagenet12-rankings work/recount --gh
python score.py work/recount/predictions.tsv "$DATA/ILSVRC2012_devkit_t12.tar.gz"
```

The expected SHA-256 of `predictions.tsv` is
`1fcc434dac136db6b89708ed6611b8c1a5588ac31eb0663e5bb32dc5726e243a`.
The scorer verifies row order and class IDs and counts the 32,088 and
41,602 hits directly.

For inference download all 350 data files and `MANIFEST.json` (664,916,692,485
bytes in total). Allow extra space for the downloader's temporary files.
The second command checks the entire model with the reader used for inference.

```bash
python ../checkpoints.py imagenet12 work/checkpoint --gh
python export.py check work/checkpoint
```

This checkpoint contains parameters and reference projections. The model
also retrieves local evidence from the user's original training tar.
No images, devkit, training filenames or executable files are in the download.

## Supply or export the frozen model

`--weights` accepts the directory formats below. Place `MANIFEST.json` at
the root. All parameter names are relative to it. The reader pins the manifest,
checks file sizes and SHA-256 on first use, disables pickle and never imports
code from the bundle.

| Directory | SHA-256 of MANIFEST.json |
| --- | --- |
| Original CPU bundle | `ae99a77e2848b6b45c20c7d6704f79bdab3468680fc0e6d847c4e51b11fb98e8` |
| Earlier export | `2c83a8606ec5f554b9fc9a4d81b3a7be22ccc3180f54d918eaab6fe7723f9ca6` |
| Data-only export | `5680c068ee448f748ee56a6945ba8005ca6f0e0315091632bede51a9444c4023` |

An original bundle holder can verify the required files **in place** with
`python export.py check /path/to/cpu-bundle`. To make a separate export, use a
new destination. Keep the result private unless you have distribution rights.

```bash
python export.py export /path/to/cpu-bundle /path/to/new-export
python export.py check /path/to/new-export
```

The export retains 350 files (664,916,628,742 bytes plus the manifest).
It saves the selected fit and feature order in `calibration.npz` and omits
training records, other fits, unused array members and software.
The current export also omits the training filename list and the photo
bank's class labels. [Training permutations](population.py) recover
all 1,069,167 assignments from the user's verified archive index. Each
one was checked against the original list and class order.
On one filesystem, `--link` shares unchanged files as hard links. Keep both
trees read-only. A write to either link changes both. Run `check` on the
destination to verify the file contents against the pinned inventory.

## Prepare ILSVRC2012

Obtain the original data under the [ILSVRC2012 access terms](https://image-net.org/challenges/LSVRC/2012/).
Place `ILSVRC2012_img_train.tar`, `ILSVRC2012_img_val.tar` and
`ILSVRC2012_devkit_t12.tar.gz` in one directory, keeping the nested training
tars intact. The image archives need about 155 GB. Replace the paths below
with your own. Use new filenames for generated outputs.

```bash
DATA=/path/to/archives
MODEL=work/checkpoint
mkdir -p output
python images.py "$DATA" output/images.npz
```

Preparation checks the archive digests, devkit metadata and validation labels,
the 1,000 synsets and per-class counts, the 1,281,167 training images and the
50,000 one-based validation IDs. It writes byte offsets without extracting
images. Keep the archives unchanged. Prediction checks the index and class
order and uses no devkit labels. Up to 96 training JPEGs are retrieved for
each query, so even a single new image needs the original **training** tar.

## Train from the original archives

Use the install and data preparation above. A fresh fit reads the training
tar, verified index, devkit class order and the numeric sampling schedule in
this repository. It needs no released parameters, saved predictions or
external training features. Run the preflight before committing resources.

```bash
python train.py --archives "$DATA" --index output/images.npz --audit-only
```

Allow **about 2 TB of free working space** in addition to the archives and
at least 96 GB of host RAM for a single worker. These are planning estimates.
The largest feature bank alone is 1.39 TB. The script releases it before
building the 645.50 GB of reference maps. This is a large offline training
job. [Training details](TRAINING.md) cover the order of fits, solver settings,
hardware assumptions and differences from the historical run.

```bash
RUN=work/training
python train.py --archives "$DATA" --index output/images.npz \
    --output "$RUN" --jobs 1 --device cpu
```

Use a new output path. Add `--through dictionary` to stop after the first
three PCA and mixture fits. To continue a stopped run use the same
environment and paths with `--resume`. The last stage checks all 350 model
paths, hashes the parameters and reloads them for a one-photo prediction.
Use the digest it prints to select your own fit explicitly.

```bash
python train.py --archives "$DATA" --index output/images.npz \
    --output "$RUN" --jobs 1 --device cpu --resume
SHA=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["manifest_sha256"])' "$RUN/model.json")
python export.py check "$RUN/model" --manifest-sha256 "$SHA"
python predict.py --weights "$RUN/model" --manifest-sha256 "$SHA" \
    --archives "$DATA" --index output/images.npz data/query.jpg
python predict.py --weights "$RUN/model" --manifest-sha256 "$SHA" \
    --archives "$DATA" --index output/images.npz --validation \
    --batch 512 --output output/local-validation.tsv
python score.py output/local-validation.tsv "$DATA/ILSVRC2012_devkit_t12.tar.gz"
```

This is a **new fit** of the classifier. The result above belongs
to the released weights. We have checked the archive populations, numerical
operators and individual fits. A full retraining and validation of this
consolidated pipeline remains unmeasured.

## Predict and evaluate

```bash
python predict.py --weights "$MODEL" --archives "$DATA" --index output/images.npz data/query.jpg
python predict.py --weights "$MODEL" --archives "$DATA" --index output/images.npz \
    --validation --first 1 --last 2 --output output/two.tsv
python predict.py --weights "$MODEL" --archives "$DATA" --index output/images.npz \
    --validation --batch 512 --output output/val.tsv
python score.py output/val.tsv "$DATA/ILSVRC2012_devkit_t12.tar.gz"
```

The CLI accepts multiple filenames per invocation. It writes `image` and
`top1` through `top5` as tab-separated columns. Scores are ranked in decreasing
order, breaking final ties by ascending synset. For a distributed run use
disjoint inclusive ranges and concatenate the rows in numeric order with
one header. `score.py` rejects partial, duplicate or reordered validation
rows, invalid synsets and repeated choices. The original TSV had SHA-256
`1fcc434dac136db6b89708ed6611b8c1a5588ac31eb0663e5bb32dc5726e243a`.

### Resources and verification

Plan for 64 GiB of RAM per process for modest batches and fast local storage.
A batch reads all 40 projection files (645.50 GB) once for multiplication.
First use also hashes each file. Responses cost another 9.85 MB per image,
plus 0.52 MB per descriptor. At batch size 512 a full run makes 98 passes,
about 63 TB of projection reads before caching. Larger batches trade RAM for
fewer passes. Other queries never contribute evidence for the current query.

* The independent scorer recomputed the table from all 50,000 original rows.
  The archive index matched the verified IDs, byte offsets and sizes for all
  1,331,167 JPEGs.
* The port replayed two training JPEGs and validation images 1 and 50,000.
  All 20 predicted synsets matched in order. This was an implementation
  check. The port has not rerun all 50,000 JPEGs.
* On an AMD EPYC 7513, one CPU thread, the four-image front end including
  startup took 188.0 s with peak RSS 22.73 GiB. The separate gallery pass
  including first-use hashing and patch extraction took 876.3 s with peak
  RSS 22.49 GiB. These runs used a shared filesystem and overlapped.
  They are separate stage measurements. A combined process holds both
  sets of parameters. The checks used PyTorch 2.5.1+cu121 with CUDA
  disabled. The CPU-only installation above avoids GPU packages.
* Different JPEG decoders, floating-point kernels and batch sizes can
  change low bits and close rankings. Preserve the ordered TSV when
  comparing runs.

## Refit the final classifier

### With the compact checkpoint

To refit all 29 slopes from the original numerical training examples, run

```bash
python ../checkpoints.py imagenet12-refit work/held --gh
python refit.py work/held --output work/refit.npz
```

This download includes the fixed class kernel and anonymous responses for
3,607 held-out training photographs. It requires neither the image archives
nor the full weights. [The data description](../checkpoints/README.md#refit-the-imagenet-classification-head)
explains the export. Fitting starts at zero and checks the frozen coefficients
only after training. We measured a maximum absolute slope difference of
`6.43e-13`. Use `--refit work/refit.npz` with `predict.py` to evaluate this
head with the full model.

### From separate measurement files

To reconstruct the numerical examples themselves, use a model with its
matching gallery calibration and the four files below. The original
fit used 3,607 queries from the ILSVRC2012 training set. Several upstream
measurements came from temporary fits excluding those photographs.
Rescoring training images with the final deployed weights would leak labels.
No validation image is used for fitting.

```bash
TRAIN=/path/to/training-measurements
python fit.py --weights "$MODEL" --patch "$TRAIN/patch.npz" \
    --gallery "$TRAIN/gallery.npz" --proposals "$TRAIN/proposals.npz" \
    --multiview "$TRAIN/multiview.npz" --output output/refit.npz
```

Pass `--refit output/refit.npz` to `predict.py` to use the refitted parameters
(`words`, `mean`, `sd`, `beta`). The filenames below are aliases. Photo keys
are relative training names. Class columns are in ascending WNID order.
Labels and ranks index those columns from zero. The reader verifies row
joins by photo key.

| Input | Required NPZ fields | Original SHA-256 |
| --- | --- | --- |
| patch | photos, words, labels, patch [3607,1000] | `6e07d3ced333d7cc3fdfbc72f5e0adc582c4b45fbd2a4a4d53c9a07a514362e3` |
| gallery | photos, classes, support [7,3607,1000] | `ed4281fa280e9f720fe7765707c6f89630c1036decfdf5c5bb5d55f44293fa75` |
| proposals | names, classes, hundred [3607,100], stats [3607,12,4] | `d2f82a8639b7e58dd6d5c401b0cee38cf4c3733b2870be4bf86106377392b931` |
| multiview | names, classes, parent [4000,1000] | `2d886e13f929b08e4b23a74d8bad7905bcc6ea64b61fa9b21ecdcda2d1e46835` |

A [new training run](#train-from-the-original-archives) writes its matching
files in `$RUN/measurements/`. In that case `gallery.npz` stores just the four
used terms (Complete, Adaptive, Mean, Joint), and `multiview.npz` contains
only the 3,607 matching rows. Check the fit against that run's model.

```bash
TRAIN="$RUN/measurements"
python fit.py --weights "$RUN/model" --manifest-sha256 "$SHA" \
    --patch "$TRAIN/patch.npz" --gallery "$TRAIN/gallery.npz" \
    --proposals "$TRAIN/proposals.npz" --multiview "$TRAIN/multiview.npz"
```

The score is shared across classes. Six response fields are standardized
within each photograph. For each class the fit estimates the mean and
population standard deviation of each field on training negatives,
excluding the current observation when constructing its fitting row.
The objective is the sum of multinomial negative log likelihoods plus
half the squared norm of the slopes in standardized units. Newton's
method starts at zero with backtracking and a maximum absolute gradient
tolerance of 1e-6. The replay converged in 10 steps (1.32e-8), with
maximum absolute coefficient difference 6.61e-13 from the frozen fit.

## What the model computes

1. [Dense features](features.py) use five half-octave scales, a 100,000-pixel
   cap, stride four and 24-pixel patches. RootSIFT and 4×4 RGB cell means
   and deviations get separate PCAs, position coordinates and diagonal
   GMMs. The global [improved Fisher](https://www.vlfeat.org/applications/apps.html)
   representation has 2 × 2 × 1,024 × 66 = 270,336 components.
2. [Fifteen score vectors](front.py) include SVMs, directed visual-word
   pairs, wavelet scattering, a hidden Markov tree, spatial match kernels,
   deformable templates and a two-stage [ConvRFM](https://arxiv.org/abs/2309.00570).
   This last branch uses patch metrics learned with average gradient outer
   products and ridge regression. Its forward map includes convolutions,
   positive-part nonlinearities and pooling. This distinction matters for
   benchmarks that exclude neural-like operations even in kernel methods.
   No pretrained neural features, distillation or external training images
   enter the classifier.
3. [Nominations](nominations.py) combine class profiles and score gaps.
   [Rank fusion](rankings.py) also uses training-photo votes and affine
   reconstruction. [Views](views.py) add evidence across reflections, scale
   origins and crops. For the top twelve classes, [local verification](photos.py)
   compares reciprocal patch matches to eight training photos per class.
4. A [second representation](patches.py) uses paired scales, a learned
   patch distance, spectral pooling, partial correlations and tile
   statistics. Its 65,536-dimensional descriptor feeds a [gallery](gallery.py)
   of 1,231,167 training references. The retrieval bank used for local
   matches has 1,069,167 entries. The two populations serve different roles.
5. [Score calibration](calibration.py) combines the shortlist evidence and
   six response fields with class similarity, within-image covariance and
   a correction for each class’s typical response to other classes. All
   1,000 classes can win. Names and image IDs only address data or label
   output rows.

### Scope of reproducibility

Use the release checkpoint for the reported model. The complete trainer
rebuilds the dictionaries, patch metrics, classifiers, retrieval banks,
projection matrices and stacked readouts from training data. It consolidates
several historical development folds, transfers calibration across visual
refits and uses portable numerical solvers. The [training notes](TRAINING.md)
identify these choices. Those differences and numerical ordering can change
fitted weights and predictions. The original validation recount, raw-image
checks and final-stage refit above are independent of this reconstruction.

## Candidate scores and active time

[Download the CSV](candidate_scores.csv) for 22,084 comparisons from project
ledgers, prediction files and result reports. Each `candidate_id` identifies
a `study`, `candidate`, `split` and `panel`. Use `role` to find the selected
model, controls and sweeps. `top1_pct` and `top5_pct` are 100 times the
corresponding hit counts divided by `n_images`, rounded to six decimals.

* `validation_full` covers all 50,000 official images. The 1,061 registry
  rows use panels `Frozen before validation` and `Validation-tuned`. Additional
  rows include the 4,624-setting rank fusion grid. Treat all validation
  results except explicitly frozen rows as validation-tuned.
* `validation_subset` gives unweighted sample or fold counts. The focused
  sample oversamples errors.
* `training` includes tuning fits, overlapping holdouts up to 50,000 images
  and restricted 40-, 50- and 64-class trials.

`active_hours` counts the union of research turns since 2026-11-21
05:35:18.647 UTC. Idle gaps add zero and concurrent work counts once.
Pinned filing times or retained file modification times can postdate scoring.
Trials filed together share a time.

Failed and superseded trials with scores remain. `same_order_as` links an
earlier identical top-five ranking where verified. Blanks leave duplication
undetermined. Lost records, unscored stops, optimizer traces and label-assisted
oracles are excluded. No competition test scores are included.

## Codex usage during development

Usage runs from the first recorded response on 2026-11-21 through
**2026-12-20 00:29:05.782791 UTC**, inclusive. This is the archived file
time of the earliest retained full validation recount for the selected
[candidate](candidate_scores.csv) `c8961309087ab` (32,088 top-one and
41,602 top-five hits). The prediction file was saved 45 seconds earlier.
The exact instant of scoring within the run is unknown.

Four ImageNet threads recorded usage, including 430 context compactions.
Two short operations threads contributed 55 responses for session recovery
and administration. Those threads are outside the research clock used for
candidate scores. An abandoned fork and 13 automatic reviews recorded no usage.

| Model | Responses | Input | Cache reads | Cache writes | Output | Reasoning | Total tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpt-6.2-astra` | 22,724 | 3,417,845,357 | 3,381,185,996 | 1,619,423 | 17,051,501 | 6,414,873 | 3,434,896,858 |
| `gpt-6.3-astra` | 61,094 | 8,951,967,716 | 8,885,819,052 | 64,017,865 | 19,901,028 | 4,886,843 | 8,971,868,744 |
| Total | 83,818 | 12,369,813,073 | 12,267,005,048 | 65,637,288 | 36,952,529 | 11,301,716 | 12,406,765,602 |

Input includes cache reads and writes. Output includes reasoning.
See [development costs](../USAGE.md) for the counting method and
API-equivalent prices.
