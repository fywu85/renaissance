#!/usr/bin/env bash
# Exercise the full feature pipeline on the compact public training and validation files.
# Run the README's compact recipe first. This script never requests a test split.
set -euo pipefail
export JOBS=${JOBS:-12} TOP_K=40 LM_MEMORY=${LM_MEMORY:-1G}
model=work/model
dir=work/five
mkdir "$dir"
bash fit_evidence.sh "$model/corpus" "$model/links.grow-diag-final-and" "$dir/models"
# Use the same German side after and before length filtering as the two domain proxies.
bash fit_lms.sh "$model/corpus.de" "$dir/models" "$model/case.de" \
    "$model/corpus.de" "$model/unfiltered.de"

for split in fit validation; do
    args=()
    if [[ $split == fit ]]; then
        source_file=work/data/fit.en
        args+=(--answers work/data/fit.de)
        short=fit
    else
        source_file=$(python evaluate.py source validation)
        short=val
    fi
    for d in 0 2 4 8; do
        DISTORTION=$d bash moses.sh decode "$model" "$source_file" "$dir/$split-$d"
    done
    python ranks.py "$split" "$source_file" "$dir/inputs/$split" "work/$short-list" \
        "$dir/$split-"{0,2,4,8} --jobs "$JOBS" --draft "work/$short/draft.de" "${args[@]}"
    python propose.py "$split" "$dir/inputs/$split" "$dir/models" "$dir/$split" \
        --jobs "$JOBS" --historical-compounds
    python measure.py "$split" "$dir/models" "$dir/$split" --jobs "$JOBS" --concurrent 2
done

OMP_NUM_THREADS=1 python run.py --workers 5 fit "$dir/fit" "$dir/model.json"
python run.py --workers 5 translate "$dir/validation" "$dir/model.json" "$dir/validation.de" --split validation
python evaluate.py score validation --hyp "$dir/validation.de"
