# Candidate and training data contract

The same learner works with the compact and expanded measurements. **A trained model is specific to its measurement schema.** Use the same preprocessing, feature order and menu convention at fit and inference.

## What the selector sees

A batch is a directory with `features.npz`. Arrays are numeric except for a scalar Unicode `schema`. All indices start at zero. Let `S` be the number of sentences and `M` the total number of alternatives, excluding each unchanged draft.

| Array | Shape and type | Meaning |
| --- | --- | --- |
| `offset` | S+1 int64 | Starts at 0 and ends at M. Consecutive offsets delimit each menu. An empty menu is allowed. |
| `coord` | M × 3 int32 | First affected token, old token count, new token count. The absolute change in length is at most five. |
| `valid` | M bool | True if printing and retokenizing gives the proposed token sequence. |
| `counts` | M × 2 × 4 int32 | Occurrences removed, then added, at orders 1 through 4. Subtract the two n-gram multisets before counting. |
| `shared`, `before` | M × p, M × q float32 | Site measurements. Each must be constant across valid alternatives at that site. |
| `varying`, `after` | M × r, M × s float32 | Measurements specific to each replacement. |
| `base` | S × 4 int32 | Training only. Clipped draft matches with the training answer. |
| `labels` | M × 4 int32 | Training only. Clipped matches of the edited sentence minus those of its draft. |

For prediction, `options.gz` is gzip-compressed UTF-8 JSON Lines. Each line is an array of pairs `[detokenized_string, tokenized_string]`, with the draft first and then the alternatives in feature order. Each proposal is one contiguous edit. Store exactly one line per source, including sources with no alternatives.

An optional `prior.de` contains a later incumbent, one detokenized translation per line. The original ensemble had already made some other edits. Transfer a proposal only when separated from the incumbent change by at least three tokens and when the two changes affect disjoint n-gram types. Otherwise keep the incumbent or choose another compatible proposal. The compact recipe starts directly from its consensus draft.

## Compact measurements

`prepare.py` reads one or more Moses n-best lists with inclusive phrase boundaries, plus their detokenized German in the same order. It gives each list equal weight and normalizes the exponentiated decoder scores within a list. Each occurrence of a repeated n-gram has its own posterior support. For example, a hypothesis with one copy votes for the first copy only.

The draft maximizes a smoothed approximation to expected log BLEU over complete hypotheses. It uses expected clipped matches, adds one to each numerator and denominator and uses the mean candidate length in the brevity penalty. Alternative phrases must translate the same English interval in another derivation. The implementation checks one phrase or two adjacent phrases in either order. It trims common ends, permits whole-word edits and tests the printed result with the scoring tokenizer.

The `moses-phrase-v1` measurements include length, position, capitalization, repetition, phrase support, expected clipped counts and the support for n-grams crossing the old and new spans. The four widths in `shared, varying, before, after` order are 13, 30, 12, 12. The compact menus and their measurements are generated entirely by the included code.

## Expanded measurements

[The expanded recipe](UPSTREAM.md) generates these files with `propose.py` and `measure.py`. The latter also calls `expanded.pack`. Skip the packing command below when starting with its output. Labs that already have compatible arrays can start here.

`expanded.py` packs the following arrays in a batch directory. It expects `offset.npy` and `valid.npy` as above and `base.npy` and `labels.npy` for fit only. Supply `options.gz` and, when applicable, `prior.de` for inference.

* `measurements.npy` is an M × 307 float32 matrix. `columns.json` is a JSON list of unique column names. `SHARED` and `VARYING` in [expanded.py](expanded.py) specify the columns used and their order. They include direct and composed bilingual phrase evidence, reordering, support from multiple ranked lists, lexical probabilities in both directions, competition for English words and changes in four word language models.
* `risk.npy` is M × 2 × 4 × 8 float32. The axes represent proposal, loss or gain, n-gram order and statistic. Positions 0, 1 and 4 carry the number of changed occurrences, total posterior support and number with unanimous support.
* `local.npy` is stored as M × 64 float32 and viewed as M × 2 × 4 × 8 in row-major order. Its sides are before and after. For each order the fields are window count, observed support, fitted support, prior, lift, residual, mass and difference from a source-conditioned estimate. The window count is omitted from the model.

The four widths are 25, 84, 28, 28. This yields 390 inputs per site and 278 per choice. A site receives the number of alternatives and per-column minima, means and maxima for its varying evidence. A choice instead receives its own measurements and deviations from the site means. Both include the shared measurements.

For a locally supplied directory tree with these files, run the following commands from the project directory.

```bash
python expanded.py fit work/expanded/fit
OMP_NUM_THREADS=1 python run.py --workers 5 fit work/expanded/fit work/expanded/model.json
python expanded.py validation work/expanded/validation
python run.py --workers 5 translate work/expanded/validation work/expanded/model.json work/expanded/val.de --split validation
python evaluate.py score validation --hyp work/expanded/val.de
python expanded.py test work/expanded/test --final-eval
python run.py --workers 5 translate work/expanded/test work/expanded/model.json work/expanded/test.de --split test --final-eval
python evaluate.py score test --hyp work/expanded/test.de --final-eval
```

### Output identity

The replay with the original expanded inputs produced the following SHA-256 digests over complete detokenized UTF-8 files with LF line endings. The verification compared predictions with the original outputs only after decoding.

| Expanded file | SHA-256 |
| --- | --- |
| Validation | `2bbb2fe0e44fe6576c136142d593c39907213af0a503b6e155709cb1eb0fd6e2` |
| Full monitored test | `befd2b47029d946aa7b9bd39d760c4783ce3f8f4a43c1dddd3e6c90ca5f21338` |

Each refit used Poisson loss, 128 boosting iterations, at most 24 leaves per tree, maximum depth five, 128 histogram bins, a minimum leaf size of 120, learning rate 0.09, L2 regularization 4 and seed 2012. Early stopping was disabled. The CPU training process used about 14.4 GiB peak resident memory with five concurrent estimators and four OpenMP threads per estimator. This figure excludes upstream candidate generation. Numerical differences in tree leaf values are possible across machines. The functional check is the sequence of choices and the resulting German text.
