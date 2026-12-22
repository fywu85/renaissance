# Development usage for ImageNet and WMT14

Through the selected results, the two workspaces recorded **24,100,960,989 tokens**
across 161,952 Codex responses. Applying Standard API prices gives **$14,833.19**.
Running the released experiments requires no model API.

| Workspace | Ordinary input | Cache reads | Cache writes | Output | Total tokens | API equivalent (USD) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [ImageNet 2012](imagenet12/README.md#codex-usage-during-development) | 37,170,737 | 12,267,005,048 | 65,637,288 | 36,952,529 | 12,406,765,602 | $7,338.64 |
| [WMT14 English → German](wmt14en2de/README.md#codex-usage-during-development) | 17,897,168 | 11,529,045,888 | 105,011,274 | 42,241,057 | 11,694,195,387 | $7,494.55 |
| Total | 55,067,905 | 23,796,050,936 | 170,648,562 | 79,193,586 | 24,100,960,989 | $14,833.19 |

## What the counts cover

Each count starts with the first recorded project response and ends at the
earliest retained evidence of the selected scores. These inclusive cutoffs
are upper bounds on when the scores became available.

| Workspace | Start (UTC) | Cutoff (UTC) | Selected result |
| --- | --- | --- | --- |
| ImageNet | 2026-11-21 | 2026-12-20 00:29:05.782791 | 32,088 top-1 and 41,602 top-5 hits on 50,000 validation images |
| WMT14 | 2026-12-04 | 2026-12-17 02:26:27.228 | 21.7962 validation BLEU and 24.3702 monitored test BLEU |

Counts include failed experiments and workspace maintenance. They exclude
subsequent research, porting and audits. Concurrent threads each consume
tokens even when their active hours overlap.

We summed `token_usage_record.payload.usage` once per unique `response_id`,
including context compactions, and checked each increment against
`thread_token_usage`. We used the response model when present and the enclosing
`turn_context.model` otherwise. Summing the displayed `token_count` events
would miss compactions and repeat some measurements.

Private session logs are excluded from the release. The published aggregates
support checking the arithmetic but cannot establish log completeness.

## Recalculate the estimate

The four token columns are disjoint. Each task README gives the underlying
counts by model. Subtract cache reads and writes from input to get ordinary
input. Output already includes reasoning.

We applied the same Standard rates to [GPT-6.2 Astra](https://developers.openai.com/api/docs/models/gpt-6.2-astra)
and [GPT-6.3 Astra](https://developers.openai.com/api/docs/models/gpt-6.3-astra).
The largest request had 254,544 input tokens, below the 272,000-token long-context
threshold. We assumed [30-minute cache writes](https://developers.openai.com/api/docs/guides/prompt-caching)
because the logs report write counts without retention times.

```text
USD = (8 × ordinary_input + 0.40 × cache_reads + 10 × cache_writes + 40 × output) / 1,000,000
```

Sum before rounding to cents. These are list-price equivalents at one service
tier across both projects. Actual subscription charges, Fast mode premiums,
non-Codex advisers, tool fees and compute costs are outside the estimate.
