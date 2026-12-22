# Renaissance

Three classical systems for image classification, translation and dexterous manipulation.
Start with the task README for installation and training. The
[checkpoint guide](checkpoints/README.md) gives the smallest download for
each result and the larger bundles for running earlier stages. Each task
uses its own Python environment. Model files live in GitHub Releases.

| Task | Method | What you can reproduce |
| --- | --- | --- |
| [Rubik’s cube](rubikcube/README.md) | Two-phase planning and calibrated Shadow E3M5 motions | [Watch](https://github.com/fywu85/renaissance/releases/tag/shadow-solve-v1) or [render](rubikcube/README.md#render-the-full-solve) the 215.40 s simulated solve from the estimated opening of OpenAI’s 2019 demo. The cube has detents. Success is sensitive to the exact starting pose and numerical environment. |
| [ImageNet 2012](imagenet12/README.md) | Fisher vectors + patch kernels | Check 64.176% top-1 and 83.204% top-5 against the official devkit. Use the released parameters and licensed images to run the classifier, or fit it from training images. |
| [WMT14 English → German](wmt14en2de/README.md) | Phrase-based decoding and learned edit selection | Recompute 24.3702 monitored-test BLEU from the released hypotheses and features, refit the decision models, or train the phrase-based systems. Rebuilding the original searches requires additional text and tools. |

The reported scores come from the released checkpoints. A fresh fit can differ.
The task READMEs explain which stages we tested and which inputs they need.
The ImageNet validation set informed development, as did the monitored
WMT14 test scores. The cube result measures one fixed release. Keep these
conditions with any reported numbers.

The [development usage report](USAGE.md) estimates API-equivalent costs for
ImageNet and WMT14 through each selected result.

## Candidate histories

The [ImageNet CSV](imagenet12/candidate_scores.csv) records top-1 and top-5 accuracy.
The [WMT14 CSV](wmt14en2de/candidate_scores.csv) records validation and monitored
test BLEU where available. Each project measures its own cumulative `active_hours`,
counting overlapping sessions once. For 155 WMT14 score pairs the time is unknown.
See the task READMEs for evaluation splits, partial measurements and timing sources.
