# Simulation model

No GPU was used for anything in this repository. `sim/` replays recorded requests against modelled vLLM replicas and a
modelled Horizontal Pod Autoscaler. This page lists what the model assumes and where each number comes from, so that you
can disagree with one of them and change it in `sim/replica.py` or `sim/replay.py`.

## Replica

A replica is one machine with eight A100 GPUs (80 GB each) that serves Llama-2-70B with vLLM. It was chosen because the
paper that published the traces also measured that model, on that machine, with vLLM: Patel et al.,
[Splitwise](https://arxiv.org/abs/2311.18677), ISCA 2024. A replica hour is therefore eight GPU hours.

| Assumption | Value | Source |
|---|---|---|
| Reading prompts | 5,000 tokens/s | Splitwise Fig. 6a, read off the chart: 9,000 to 10,500 tokens/s on eight H100. Table IV: the time to first token on A100 is 1.9 times that on H100. |
| One step that generates a token for each running sequence | 40 ms for one sequence, 80 ms for 64, linear in between and beyond | Splitwise Table IV: 40 ms between tokens on A100 (conversation, median). Section III-C: a batch of 64 doubles it. Beyond 64 sequences the line is an extrapolation; the conversation trace gets there when it has too few replicas. |
| A step that does both | the two times added up | Chunked prefill shares the step between prompts and generated tokens. |
| Tokens in one step | 2,048 | vLLM's default for the API server on A100, [`arg_utils.py`](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/engine/arg_utils.py) |
| Sequences running at once | 256 | same |
| KV cache | 1,300,000 tokens | 640 GB, of which vLLM uses 92% by default, minus 138 GB of weights, at 327,680 bytes per token (80 layers, 8 key-value heads of 128, two bytes). These traces never use more than 365,000; the sensitivity table has a row where the cache is too small. |
| From the creation of the pod to its first request | 180 s | Microsoft measured [175 to 181 s](https://techcommunity.microsoft.com/blog/linuxandopensourceblog/dissecting-llm-container-cold-start-where-the-time-actually-goes/4508831) of vLLM start-up for Llama 3.1 8B on one A100, without the image pull, and 311 to 344 s with it. Feedly reports [5 min 50 s](https://feedly.com/engineering/posts/fast-autoscaling-on-gpus) after optimising theirs. A 70B model has more to load, so 180 s is on the fast side. |

The scheduler follows vLLM 0.36.0 ([`scheduler.py`](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/core/sched/scheduler.py)):
running sequences first, then waiting requests in order of arrival, for as long as there are tokens left in the step, a
free sequence slot and room in the KV cache for the whole prompt. When the cache is full the newest sequence goes back to
the queue and is read again. A request "starts" when it leaves the queue, which is what
`vllm:request_queue_time_seconds` measures.

## Deployment and autoscaler

- Requests go to the ready replicas in turn. A request stays with its replica: when a new one becomes ready, the queues
  that already exist do not move.
- The autoscaler runs every 15 seconds, with a tolerance of 10%, up to four more pods or twice as many at a time, and a
  scale-down window of 300 seconds. Those are the defaults of Kubernetes. The arithmetic in `sim/hpa.py` was compared with
  the controller's own functions, compiled from Kubernetes v1.34.2, on 129,233 random steps: every answer was the same.
  A sample of those answers is in `tests/data/hpa-v1.34.2.txt` and the tests replay it.
- A pod is paid for from its creation, so the cold start costs money. The newest pod is removed first, close to
  what Kubernetes does. A removed pod gets no new requests, finishes those it has, and is paid for until then.
- Every replay starts with 2 replicas, may go up to 20, and stops being paid for at the last request.
- Policies see the state of the replicas at each sync, without the delay that a Prometheus scrape would add.

## Not modelled

- Prefix caching. Both traces give sizes and not contents, so no request shares a prefix with another.
- Everything that makes real throughput vary: thermal limits, other tenants, tokenization, the API server's own CPU time.
- Clients that give up or retry. Here a late request waits for as long as it takes.
- Nodes. A new pod always finds a GPU.
- The rest of the day. Each trace covers less than an hour, too short to say what a deployment costs at night.
