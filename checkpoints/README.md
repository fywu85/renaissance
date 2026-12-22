# Model and replay downloads

The [GitHub release](https://github.com/fywu85/renaissance/releases/tag/checkpoints-v1)
stores the large binary files separately from the code. Run the examples
from the repository root with Python 3.10 or later. For a private checkout,
sign in with [GitHub CLI](https://cli.github.com/) and keep `--gh`. For a
public download omit `--gh`. The downloader needs only the Python standard
library for public downloads.

| Bundle | Installed size | What it lets you check |
| --- | ---: | --- |
| `rubikcube` | 213 kB | Replay 10,770 recorded commands on a fresh simulation and render the full solve. The solver can also generate these commands from scratch. |
| `imagenet12-rankings` | 3.95 MB | Recount 50,000 original validation predictions against the official ImageNet devkit. |
| `imagenet12-refit` | 184 MB | Fit the 29 final coefficients from training measurements, using the frozen class kernel. |
| `imagenet12` | 664.92 GB | Run the trained classifier on raw images with the original ImageNet training gallery. Supply the licensed archives separately. |
| `wmt14en2de` | 1.20 GB | Recompute the German outputs with the fitted edit selector or fit its five regressors again. Includes machine translations and numerical examples. |
| `wmt14en2de-ensemble` | 4.40 GB | Recompute the two earlier translation branches or refit all ten upstream decision models. Install alongside `wmt14en2de`. |
| `wmt14en2de-decoders` | 91.35 GB | Load 66 trained decoder and evidence files. See the [search instructions](../wmt14en2de/DECODERS.md) for required language models and tools. |

## Smallest checks

Install the dependencies documented in the relevant task directory first.
Choose a fresh output folder for each task.

```bash
python checkpoints.py rubikcube rubikcube/out/replay --gh
(cd rubikcube && python -m shadow verify out/replay)
```

Use the [video instructions](../rubikcube/README.md#render-the-full-solve)
with `out/replay` as the recording directory to make the MP4.

```bash
python checkpoints.py imagenet12-rankings imagenet12/work/recount --gh
python imagenet12/score.py imagenet12/work/recount/predictions.tsv /path/to/ILSVRC2012_devkit_t12.tar.gz
```

The TSV contains the five predicted synsets per image in validation order.
The scorer obtains labels independently from the devkit. This checks the
reported counts. Testing the raw-image classifier requires the fitted model
and licensed photographs.

### Refit the ImageNet classification head

This experiment needs only NumPy, SciPy and threadpoolctl from
[the ImageNet requirements](../imagenet12/requirements.txt).

```bash
python checkpoints.py imagenet12-refit imagenet12/work/held --gh
(cd imagenet12 && python refit.py work/held --output work/refit.npz)
```

`queries.npz` holds 3,607 training examples in a shuffled order. Each row
contains an integer target and ten numerical responses for each of the
1,000 candidate classes. These are the outputs of `fit.measurements`,
before forming the design matrix or fitting the slopes. The export
applies the same NumPy `default_rng(2012).permutation(3607)` to both
arrays and omits the source identifiers. It contains no validation rows.
The second file, `calibration.npz`, also belongs to the full classifier.
Training uses its fixed class kernel. After fitting, the program compares
the estimated parameters to the deployed values with absolute tolerance
`1e-7`. The output works with `predict.py --refit`.

### Recompute the WMT14 decisions

```bash
python checkpoints.py wmt14en2de wmt14en2de/work/checkpoint --gh
(cd wmt14en2de && python release.py work/checkpoint validation --check-only --verify-search)
```

To regenerate the earlier decisions too, add the ensemble in the same folder.

```bash
python checkpoints.py wmt14en2de-ensemble wmt14en2de/work/checkpoint --gh
```

Both bundles use recorded search results and numerical features.
For translation, scoring and retraining see the
[expanded WMT14 instructions](../wmt14en2de/CHECKPOINT.md).

## Large model downloads

For classification from raw images, first check the
[ImageNet archive and storage requirements](../imagenet12/README.md).
Download into an empty directory and keep the original file layout.

```bash
python checkpoints.py imagenet12 imagenet12/work/checkpoint --gh
```

For the optional WMT14 search and evidence models, install all three
WMT14 bundles together. Verified files will be reused.

```bash
python checkpoints.py wmt14en2de wmt14en2de/work/checkpoint --gh
python checkpoints.py wmt14en2de-ensemble wmt14en2de/work/checkpoint --gh
python checkpoints.py wmt14en2de-decoders wmt14en2de/work/checkpoint --gh
```

The original searches also use separately obtained language data and
external toolchains. The [decoder guide](../wmt14en2de/DECODERS.md)
lists those inputs and explains how to retrain the searches.

## Integrity and restarts

Each JSON inventory pins the GitHub asset name, byte count, SHA-256 and
asset ID, along with the expected contents. The downloader checks every
asset and each installed file. If a part times out or ends early, the
downloader retries it twice. Repeating a command reuses verified files.
Files larger than one asset retain their checked prefix in a sibling
`.partial` file after interruption. Move aside a corrupted final file
before retrying. Use one downloader per destination.

Budget the installed size plus 4 GB of temporary space per worker. The
default is two workers. Set `--jobs 1` for a smaller working footprint.
To verify a completed download offline, use the same command with
`--verify` in place of `--gh`.

The downloads exclude source corpora, evaluation references and ImageNet
images. Check the task instructions for the specific datasets and software
needed for each experiment.
