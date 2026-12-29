# 1. Derive demand from arrivals

## Context

This project started from a rule that looks right:

    replicas = (arrival rate + backlog / target wait) / best throughput of a replica that had a queue

It serves what arrives and empties the queue within the target wait. On real traffic it orders replicas for a queue that
will be gone before they are ready. After a burst, a queue of 500,000 tokens and a target of 10 seconds ask for 50,000
tokens per second, which is ten replicas more. They start three minutes later, when the two replicas that were already
there have long emptied the queue.

## Decision

**Demand** is the lowest steady rate at which no request of the last five minutes would have waited longer than the
target. Tokens that arrive within some time all start soon enough if they can be processed in that time plus the target
wait. So for every stretch of time that ends now, the planner divides the tokens that arrived in it by its length plus
the target wait, and takes the highest result. What was already waiting when the five minutes began counts as if it had
arrived then.

**Throughput** is the average of the last 20 observations of a replica with a queue, not the best one.

For the same share of requests in time (`uv run python -m sim.compare`):

| Trace | This rule | The first rule |
|---|---|---|
| code | 83.0% in 4.97 replica hours | 84.3% in 8.14 replica hours |
| conversation | 98.4% in 4.18 replica hours | 98.5% in 3.89 replica hours |

## Consequences

- On the conversation trace, which has no bursts to overreact to, the first rule does as well with 7% fewer replica
  hours.
- The best observation would also be cheaper on these traces: with a target load of 0.6 it gets 84.0% of the coding
  requests in time for 5.19 hours and 98.8% of the others for 3.92. But vLLM counts a prompt when all of it has been
  read, so with long prompts some intervals look faster than a replica is, and the best one is always one of those. With
  prompts ten times as long (`--scenario "prompts ten times as long"`) the share of coding requests in time falls from
  84.0% to 59.9% at that setting, and from 83.0% to 74.5% with the average. A setting that has to be tuned again for
  every length of prompt is what this scaler is meant to avoid.
- An average that is too low is never corrected, because too many replicas have no queue to learn from. It wastes money
  quietly. One that is too high leads to a queue, and corrects itself.

## Alternatives considered

- Dividing the backlog by the target wait plus the cold start, so that nobody orders replicas for a queue that will be
  gone. With a cold start of three minutes the target wait then hardly matters: 10 seconds become 190 and 60 become 240.
  It also needs a setting that says how long a cold start is.
- Forecasting. The coding trace goes from nothing to a full load within a minute, and nothing in the minutes before
  announces it.
