# Fitting Fisher vectors + patch kernels

[Run the commands in the README](README.md#train-from-the-original-archives)
from `imagenet12/`. [train.py](train.py) fits every prediction component from
the original ILSVRC2012 training archive and image-level class labels. The
index and devkit supply the verified synset order. Only the training tar is
opened during fitting. The architecture, settings and choice of the reported
checkpoint reflect repeated inspection of **official validation** results.

## Reproduction boundary

The downloadable checkpoint holds the parameters used for the reported
64.176% top 1 and 83.204% top 5 on all 50,000 validation images. The fresh
trainer implements the selected methods in a single schedule. The original
work fitted different components at different times, sometimes on different
folds or using different numerical backends. Some intermediate fits have
been retired. There is no claim of byte-identical retraining, or of a score
for a fresh fit.

* The archive index, both seeded training splits, full local reference order,
  40 projection-group identities and counts, the two global dictionary samples,
  opponent dictionary sample and training order, both 180,000-image SVM
  samples, specialist training groups, pair calibration rows, both sets of
  profile folds and the groups below were checked against retained records.
* This version consolidates several development fits. It omits the original
  searches and uses the fixed settings below. The historical eight-list
  rank fit used the profile sample and fold-specific coefficients for
  out-of-fold predictions. This trainer fits it once on the separate
  `ranks` group, then uses that model when building the profiles. The
  historical rank prior used combined profile ranks on 8,000 photos
  that included the transfer group. The trainer uses template ranks on
  the remaining arbiter examples. See the precise overlaps below.
* Numerical differences include accumulation order, a streamed CPU or tensor
  implementation of the solvers, and a fresh optimizer history when resuming
  a patch readout. The trainer stores just the selected fields of several
  models. The photo-pair temperatures and rank-prior coefficients are
  re-estimated and stored in the local model. The frozen reader retains
  the original constants when those fields are absent.

## Populations and data flow

[population.py](population.py) uses NumPy's default generator with seed 2012.
Within each of 1,000 sorted synsets it permutes lexicographically sorted
training basenames. Fifty per class are held out, leaving 1,231,167 for
development. The full fit uses all 1,281,167 in a separate fixed permutation.
Photographs are addressed by their numeric row in the verified tar index.

[training/sampling.npz](training/sampling.npz) preserves integer vectors of
positions in those permutations. This small file is part of the recipe.
[The sampling code](training/sampling.py) checks its SHA-256. `prefix`
selects 180,000 development rows for the patch pipeline and `opponent`
selects 3,000 for the colour dictionary. `color_prefix` fixes the first
360,000 development examples of the opponent classifiers. The remaining
development rows follow in their original order and `color_tail` appends
the held split for the final fit. `extension` indexes the full permutation.
It preserves the 90,000 extra photos for two enlarged SVMs, including the
result of the original duplicate exclusion. The two `*_duplicates`
vectors flag positions in the first-pass calibration samples described
below. The other vectors index the held split. The schedule contains no
pixels, names, class labels or predictions. Inference does not read it.

After excluding 443 exact content matches, the development fit uses the
following roles among the remaining 45,950 held photographs. None contributes
to the underlying development visual fits. They may enter the subsequent
full visual refit.

| Group | Photos | Use |
| --- | ---: | --- |
| `ranks` | 5,000 | Pair temperatures, two-view sigmoid fits and whole/center rank fusion |
| `profiles` | 5,000 | Class profiles and cross-fitted template coefficients |
| `fusion` | 8,000 | Shortlist score coefficients |
| `arbiter` | 9,393 | Winner changes and the rank distribution |
| `patch` | 8,000 | Relative patch scales, spatial correction and gallery scores |
| `transfer` | 3,607 | Background statistics and the last 29 slopes |

The first four groups are disjoint. The independent patch branch takes
positions 17–24 per class after withholding the excluded and transfer
rows. It can reuse photos from those four groups. The original 13,000-row
arbiter list included the 3,607 transfer photos. The fresh fit removes them
from that list and reserves them for the final stage across both branches.

The other held rows are unused in this calibration schedule. Stage names
below also work with `--through`. Add `--resume` to proceed in the same
directory. The `--audit-only` command checks the training populations and
the order of all specialist samples and projection groups before fitting.

## Visual fits

1. **Dictionary and global scores.** [Dictionary fitting](training/dictionaries.py)
   samples up to 200 grid sites from each of five photos per synset. Each
   channel has 64 PCA coordinates plus position and a 1,024-component
   diagonal GMM. Seeds 2013 and 2014 start the two fits. The opponent
   descriptor joins three RootSIFT histograms, reduces them to 96 dimensions
   and appends position. It uses up to 128 sites per image, seeds 730871
   and 730872, and 512 Gaussians. Mixtures use six Lloyd iterations and
   EM with a relative likelihood tolerance of 1e-4, a variance floor and
   limits of 40 steps for the global channels and 20 for opponent colour.
   [Global heads](training/global_heads.py) use linear one-vs-rest hinge
   SVMs with C = 1 and a regularized unit bias feature. The [dual solver](native/dual.c)
   updates the scores inside each block of 128. It shuffles blocks and
   their rows per pass, using seed 2012 or 730637 for opponent features.
   The first global classifier has two passes and the second has six.
   Other SVMs use two passes. These are fixed compute budgets.
   [Margin calibration](training/alignment.py) fits smoothed sigmoids after
   the first 2,511 blocks, using 50 more photos per class outside both
   the prefix and the dictionary. After excluding exact content matches,
   a class discriminant uses 49,856 of these in development and 49,861
   in the full fit, shrinking the covariance halfway toward its diagonal.
   Scores on the first 128 blocks align each later SVM to the early one.
   The within-word SVMs normalize the first and second gradients jointly.
   Covariance variants whiten them with 25% shrinkage and preserve total
   energy. The transform is folded into the weights. Shared anchor images
   (eight per class, seed 202611225) align the normalized and covariance
   classifiers across the two phases using the original and reflected views.
2. **Photo retrieval.** Project the global vector with 4,000 landmarks,
   retain 512 centered Nyström components and learn a 128-dimensional
   discriminant projection on 90,000 training photos. Concatenate it with
   the leading 128 native coordinates. Seed 22428243 determines the eight
   anchors and 200 readout visitors per class. Exclude landmarks, anchors
   and visitors from this bank, leaving 1,019,167 development or 1,069,167
   final references. [Photo training](training/photo_heads.py) fits a
   ten-coefficient affine reconstruction score on 20 visitors per class.
   Mine negatives from visitors' closest 128 references, excluding cosine
   similarities of at least 0.98 in either view. Each exemplar SVM uses
   up to 16 negatives, margin 0.75 and penalty 4. The two pairwise banks
   solve 499,500 regularized discriminants each. The second uses a
   192-dimensional opponent projection learned on 90,000 examples, with
   covariances estimated on 210,000 others. Fit two nonnegative temperature
   weights using 5,000 separate visitors.
3. **Specialists.** Development uses the original global sample for local
   RootSIFT mixtures, two Gaussian children per parent, a conditional RGB
   model and 64 directional words. The first 90,000 `prefix` rows train
   those SVMs. The first 90,000 `color_prefix` rows supply the separate
   texture sample. Seed 22423171 partitions the next 210,000 into examples
   for structure and readout. In the full refit, a within-synset filename
   hash with seed 22706849 selects 300 per class. The first five supply
   the local dictionaries and the first 90 supply the SVMs. In both phases
   [texture fitting](training/texture_heads.py) extends the conditional
   colour and split-Gaussian SVMs to 180,000 using all of `prefix` in
   development and the separate `extension` during refit.
   The scattering vocabulary uses 24 sites from each of three photos per
   synset and 256 Gaussians. Fit the four-state
   wavelet tree by eight EM iterations on 2,000 images and a ridge
   classifier on 30,000 others. The two-level convolutional recursive
   feature machine alternates analytic gradient outer products on 4,000
   examples with ridge fits on 90,000, using seed 22420791.
   [Spatial fitting](training/parts.py) learns four Nyström dictionaries
   on 8,000 photos and two sparse deformable templates per class on
   48,000. Both ridge heads use 150,000 separate readout photos.
4. **Rank and view calibration.** [Rank training](training/ranking.py)
   calibrates mirrored margins and learns a 60-term combination of eight
   rankings. Fit the conditional likelihood on nominated training labels,
   with 1e-4 L2 on mean loss and up to 200 L-BFGS iterations. Gaussian
   thumbnail models use a 32-dimensional whitened PCA.
   [Fusion training](training/fusion.py) builds class templates for
   fifteen classifiers. A seeded permutation (22706849, class index) holds
   out one profile per class in each of five folds. Learn the 60 coefficients
   using queries scored against the other four folds. Use all five examples
   per class at inference. Next fit a conditional 91-term shortlist regression
   and a logistic decision between nominated winners. Both template and
   shortlist fits use a penalty of 0.001 on the mean-loss scale. The rank
   prior is a shifted power law fitted by maximum likelihood. The
   `proposals` stage recomputes multiview scores and reciprocal photo
   matches for the transfer group.
5. **Patch metric and readouts.** [Metric learning](training/metric.py)
   estimates paired-scale variances, fits 512 centers in 127 dimensions
   and learns a trace-constrained distance by differentiating through
   leave-one-out ridge regression. It uses 64,000 photos, 256 paired sites
   per photo, 40 classes by four photos per batch and eight passes with
   seed 20130114. [The patch heads](training/patch_heads.py) train on
   65,536 spectral or 130,816 partial-correlation features. Cache in
   float16, center and normalize, then use [streamed L-BFGS](training/solvers.py)
   with six history pairs. Minimize half the squared weight norm plus
   ten times summed multinomial loss. Stop when squared gradient norm
   divided by twice the objective is at most 0.005, or raise after 200
   iterations. The spatial readout learns the relative logit scales and
   the correction from adjacent tiles.

## Full refit, reference maps and final fit

The `refit-*` stages repeat the visual fits on the full training permutation
or its specified subsets. The opponent vocabulary, learned patch metric,
development profiles and stacked score coefficients stay fixed. A second
set of development parameters remains available to generate out-of-fit
patch measurements. The final 3,607 query rows are never predicted using
the full refit to produce their training targets or features.

[Reference training](training/reference.py) partitions the 1,231,167
development images into twenty groups of 32 per class and twenty groups
of the remainder, with seeds 20131112 and 20131118. Each map solves
centered linear kernel ridge regression with one output per reference.
It stores the folded projection, intercepts and column norms. The common
65,536-square scatter supplies a further thirteen class directions per
synset. The trainer fits four gallery readouts and a baseline on the patch
group. It derives the class kernel by regressing each normalized class
prototype on the others under a sum-to-one constraint.

[Transfer](training/transfer.py) writes the four local measurement files.
[fit.py](fit.py) then joins the rows and fits the same final objective
used in the release. Its independent replay with the historical files
recovered the 29 slopes within 6.61e-13. Keep the local measurement files
and all temporary data private. Only `model/` and its manifest digest
are needed in addition to the code and the licensed archives for prediction.

## What has been checked

* A clean source archive built the native library and passed the offline
  tests. These include small fits, derivative and coefficient checks,
  resume after interruption and loading a locally fitted image classifier.
  The training preflight ran on the original archive index, checked
  the ordered populations and extracted features from three training JPEGs.
* All 350 exported parameter files passed SHA-256 verification. Replaying
  the last fit with the original four measurement tables recovered the
  29 coefficients within 6.61e-13 maximum absolute error. This checks
  the final regression independently of the upstream training stages.
* [The validation recount and JPEG checks](README.md#predict-and-evaluate)
  concern the released model. The full fresh training schedule and a full
  raw-image validation pass with the port have not been run. No runtime
  or accuracy for a full retraining is established.

## Resource planning and restart

Run on Linux with fast local storage. The CPU command works with the
documented CPU wheel. A CUDA-enabled build of the same PyTorch version
and `--device cuda` can offload supported tensor operations. The archive
reader, VLFeat, some dense linear algebra and inference remain on CPU.
CPU-only execution can be very slow. No full wall-time estimate has been
validated for this implementation.

* One full float32 global cache is 1,385,382,248,448 bytes before headers.
  Stages remove large temporary caches as they finish. Reference fitting
  temporarily keeps about 645 GB of descriptors beside 645.50 GB of
  fitted maps. Allow 2 TB of free space for a single clean run and extra
  space for the licensed archives and any downloaded model.
* The float64 scatter is 34.36 GB before workspaces. Allow 96 GB host
  RAM for one worker and monitor usage before increasing `--jobs`.
  Use a large-memory GPU if enabling CUDA. Independent encoder workers
  share model arrays and allocate their own temporary buffers. Control
  BLAS and OpenMP thread counts to avoid oversubscription.
* `progress.json` records completed stages, wall time for their successful
  invocation and the process peak RSS in KiB. A lock prevents concurrent
  writers. Reuse the same code, index and environment when resuming.
  Completed feature shards, mixture steps, SVM epochs and patch weights
  can be reused. An interruption may repeat work since the last saved
  boundary. A separate output directory is required for a changed recipe.
* `freeze` hashes the local parameters and checks a training query through
  the prediction interface. This tests the file format. Score the validation
  split with the separate commands in the README.
