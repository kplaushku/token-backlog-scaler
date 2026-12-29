# 2. Count computed prompt tokens

## Context

The rule needs to know how many tokens arrived, how many are waiting and how fast a replica gets through them. vLLM has
several counters that look right. They were compared on vLLM 0.36.0 (CPU build, `facebook/opt-125m`).

First, 800 prompt tokens, the same 800 twice more, and 800 others:

| Request | `prompt_tokens_total` | `prompt_tokens_by_source_total`, `local_compute` | `local_cache_hit` |
|---|---|---|---|
| 800 tokens | 800 | 800 | 0 |
| the same again | 800 | 32 | 768 |
| the same again | 800 | 32 | 768 |
| 800 others | 800 | 800 | 0 |

vLLM keeps the prefix cache on by default. If a scaler counts all prompt tokens and the share of cached ones grows, the
demand it sees stays the same while the work shrinks, and nothing ever corrects it: with too many replicas there is no
queue, and without a queue there is no new measure of how fast they are.

Then ten requests of 100 to 1,000 tokens, with 300 tokens of answer each, on four sequence slots. The histogram
`request_prompt_tokens` is the obvious source for the average size of a prompt:

| After | Requests waiting | First tokens | Prompt tokens | Requests in the histogram | Tokens in the histogram |
|---|---|---|---|---|---|
| 6.7 s | 6 | 4 | 1,000 | 0 | 0 |
| 100.7 s | 6 | 4 | 1,000 | 2 | 300 |
| 108.8 s | 2 | 8 | 3,600 | 4 | 1,000 |

vLLM adds a request to the histogram [when it finishes](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/metrics/loggers.py)
and moves the token counters [when it gets its first token](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/metrics/stats.py).
For a minute and a half there was a queue and the histogram was empty. After that it knew only the shortest requests.

## Decision

Work is `vllm:prompt_tokens_by_source_total` with the source `local_compute`. The average size of a prompt is its
increase over that of the count of `vllm:time_to_first_token_seconds`, which moves at the same moment.

## Consequences

- vLLM 0.16 or later.
- The tokens that wait are an estimate: the requests waiting times that average. Those that wait may be larger, and how
  much of them is cached is known only when they start.

## Alternatives considered

- Counting generated tokens as work too, with a weight. The weight depends on the model and the GPU, so it would have to
  be measured for each. Generation is not ignored: it slows the prompts down, and their speed is what is measured.
- Waiting for the exact number of tokens in the queue. [Pull request 59097](https://github.com/vllm-project/vllm/pull/59097)
  proposes `vllm:num_queued_tokens`. If it is merged, it replaces one multiplication in `planner.py`.
