# Codex usage during development

Across all three workspaces, 316,539 model responses used **47,063,730,480 tokens**.
Applying Standard API prices gives **$27,974.10**. This estimate covers recorded
development work. Running the released experiments requires no model API.

| Workspace | Ordinary input | Cache reads | Cache writes | Output | Total tokens | API equivalent (USD) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Rubik’s cube](rubikcube/README.md#codex-usage-during-development) | 111,596,460 | 14,127,131,130 | 9,660,726 | 43,053,892 | 14,291,442,208 | $8,362.39 |
| [ImageNet 2012](imagenet12/README.md#codex-usage-during-development) | 37,253,692 | 12,754,945,984 | 69,182,048 | 38,059,097 | 12,899,440,821 | $7,614.19 |
| [WMT14 English → German](wmt14en2de/README.md#codex-usage-during-development) | 19,574,239 | 19,636,149,731 | 156,615,690 | 60,507,791 | 19,872,847,451 | $11,997.52 |
| Total | 168,424,391 | 46,518,226,845 | 235,458,464 | 141,620,780 | 47,063,730,480 | $27,974.10 |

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
tier across all projects. Actual subscription charges, Fast mode premiums,
non-Codex advisers, tool fees and compute costs are outside the estimate.

## What the counts cover

We included project threads from the first recorded response in each workspace
(November 21 for ImageNet, November 22 for the cube and December 4 for WMT14,
all in 2026) until **2026-12-20 06:56:21 UTC**, exclusive. This is the timestamp
of the initial Renaissance commit, `b9e490a`. The cutoff excludes later porting,
audits and research. Counts include failed experiments and workspace maintenance.
Concurrent threads each consume tokens even when their active hours overlap.

We summed `token_usage_record.payload.usage` once per unique `response_id`,
including context compactions, and checked each increment against
`thread_token_usage`. We used the response model when present and the enclosing
`turn_context.model` otherwise. Summing the displayed `token_count` events
would miss compactions and repeat some measurements.

We priced only the two development models. The cube workspace also recorded
10,906,794 tokens in 135 automatic reviews without a comparable model price.
Those tokens are separate from the table. Missing logs cannot be reconstructed.
The private session logs are excluded from the release, so the published
aggregates support checking the arithmetic but cannot establish log completeness.
