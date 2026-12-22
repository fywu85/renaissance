# Renaissance

Three classical systems for image classification, translation and dexterous manipulation.
Run the commands from each task directory in a separate Python environment.
The pinned dependencies and external data requirements differ across tasks.

| Task | Method | What you can reproduce |
| --- | --- | --- |
| [Rubik’s cube](rubikcube/README.md) | Two-phase planning and calibrated Shadow E3M5 motions | Reproduce the 215.40 s simulated solve from the estimated opening of OpenAI’s 2019 demo and [render the full video](rubikcube/README.md#render-the-full-solve). The cube has detents. Success is sensitive to the exact starting pose and numerical environment. |
| [ImageNet 2012](imagenet12/README.md) | Fisher vectors + patch kernels | Run the small example, then use the documented gallery, fitted parameters and licensed images for the full classifier. |
| [WMT14 English → German](wmt14en2de/README.md) | Phrase-based decoding and learned edit selection | Train the public recipe from parallel text. Reproducing the expanded result also requires upstream models and hypothesis lists. |

The task READMEs describe the evaluation splits, calibration and limits of each
result. The ImageNet validation set informed development, as did the monitored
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
