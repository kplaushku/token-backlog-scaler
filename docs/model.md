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
free sequence slot and room in the KV cache for the whole prompt. When the cache is full the newest sequence goes back
to the queue and is read again. A request "starts" when it leaves the queue, which is what
`vllm:request_queue_time_seconds` measures.

## Deployment and autoscaler

- Requests go to the ready replicas in turn. A request stays with its replica: when a new one becomes ready, the queues
  that already exist do not move.
- The autoscaler runs every 15 seconds, with a tolerance of 10%, up to four more pods or twice as many at a time, and a
  scale-down window of 300 seconds. Those are the defaults of Kubernetes. The arithmetic in `sim/hpa.py` was compared
  with the controller's own functions, compiled from Kubernetes v1.34.2, on 129,233 random steps: every answer was the
  same. A sample of those answers is in `tests/data/hpa-v1.34.2.txt` and the tests replay it.
- A pod is paid for from its creation, so the cold start costs money. The newest pod is removed first, close to
  what Kubernetes does. A removed pod gets no new requests, finishes those it has, and is paid for until then.
- Every replay starts with 2 replicas, may go up to 20, and stops being paid for at the last request.
- Policies see the state of the replicas at each sync, without the delay that a Prometheus scrape would add.

## Sensitivity

One assumption changes at a time. The base is what this page describes, with a target wait of 10 seconds. The output is
also in [sensitivity.txt](sensitivity.txt), and `--scenario "cold start 60 s"` shows one line in full.

```
$ uv run python -m sim.compare --sensitivity
What the other policies cost, compared with this scaler, to get as many requests in time.
Settings are picked for each line after seeing the results. A dash means that no setting gets there.

                                  this scaler       fixed         GPU     waiting   in flight load tested
base                      code  83.0%  4.97 h         -4%       +117%           -       +123%        +20%
base                      conv  98.4%  4.18 h         -7%       +190%           -        +35%        -22%
start within 5 s          code  76.5%  5.51 h        -13%        +96%           -       +101%         +9%
start within 5 s          conv  96.6%  4.32 h        -10%       +182%           -        +30%        -24%
start within 30 s         code  92.6%  3.60 h         +6%       +200%           -       +185%       +136%
start within 30 s         conv 100.0%  3.98 h        -27%       +206%           -        +42%        -18%
cold start 30 s           code  85.8%  4.98 h         -4%        +90%       +208%        +27%         +3%
cold start 30 s           conv 100.0%  3.37 h        +16%       +420%           -         -2%         -3%
cold start 60 s           code  84.8%  4.98 h         -4%        +73%           -        +61%         +4%
cold start 60 s           conv 100.0%  3.44 h        +13%       +376%           -        +10%         -5%
cold start 420 s          code  73.2%  5.03 h        -24%       +113%           -       +156%        +39%
cold start 420 s          conv  91.0%  3.78 h        -23%        +65%           -        +94%        -14%
replicas twice as fast    code  93.8%  2.83 h         +1%        +37%           -       +176%         +8%
replicas twice as fast    conv 100.0%  1.95 h         +0%       +396%           -         +6%         -0%
replicas half as fast     code  77.6%  9.73 h        -22%        +55%        +65%        +19%        +16%
replicas half as fast     conv  89.8%  8.61 h        -32%       +101%        +80%        +32%         -9%
KV cache of 60,000 tokens code  83.4%  5.04 h         -5%       +117%           -       +123%        +20%
KV cache of 60,000 tokens conv  92.0%  6.16 h        -37%       +181%           -         -7%        -22%
least busy replica first  code  83.4%  5.06 h         -6%       +133%           -       +124%        +17%
least busy replica first  conv  98.4%  3.97 h         -2%       +212%       +157%        +47%        -17%
at most 10 replicas       code  83.0%  4.97 h         -4%        +56%        +71%        +42%        +19%
at most 10 replicas       conv  98.4%  4.18 h         -7%        +94%           -        +23%        -22%
scale-down window 900 s   code  87.1%  6.12 h        -22%       +153%       +159%         +9%         +4%
scale-down window 900 s   conv  98.4%  4.62 h        -16%       +163%       +180%        +43%        -22%
prompts ten times as long code  74.5%  4.43 h         +8%        +34%           -        +76%        +17%
prompts ten times as long conv  97.0%  2.85 h        +36%       +107%           -        +51%        +10%
```

- The fixed size is cheaper than this scaler in 19 of the 26 lines. It is the size that turned out to be right for that
  line, which nobody knows beforehand.
- The load-tested work rate is cheaper in 11 of the 13 lines for the conversation trace and dearer in all those for the
  coding trace. In the base case its best target is 60% of the tested capacity for one and all of it for the other.
- Requests in flight are cheaper in two lines, by 2% and 7%. Requests waiting get there in 7 of the 26, for 65% to 208%
  more.
- With a small KV cache this scaler wastes most. A replica whose cache is full throws out sequences and reads their
  prompts again, so at its limit it is slower than when it is comfortably busy. The scaler only measures replicas at
  their limit, and asks for more of them than would do.

## Not modelled

- Prefix caching. Both traces give sizes and not contents, so no request shares a prefix with another.
- What makes real throughput vary: thermal limits, other tenants, tokenization, the CPU time of the API server.
- Clients that give up or retry. Here a late request waits for as long as it takes.
- Nodes. A new pod always finds a GPU.
- The rest of the day. Each trace covers less than an hour, too short to say what a deployment costs at night.
