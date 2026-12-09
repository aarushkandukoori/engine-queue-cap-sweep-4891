# Engine Queue Depth Sweep in a Toy Batching Engine

A toy batching engine on synthetic data shows how the depth of its local queue trades empty batch slots against requests that age past their timeout, for two output length mixes.

Inspired by Novotny et al., Cap-and-Track: Optimizing LLM Inference Request Dispatch Across Shifting Capacity (arXiv:2611.24891). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/engine-queue-cap-sweep-4891/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Short mix: smallest cap near best goodput (requests) | 16 |
| Short mix: goodput at that cap (requests per tick) | 2.2489 |
| Short mix: useful slot share with no queue | 0.8027 |
| Short mix: useful slot share at that cap | 0.9934 |
| Short mix: timeout share at largest cap | 0.6616 |
| Long mix: smallest cap near best goodput (requests) | 4 |
| Long mix: goodput at that cap (requests per tick) | 0.5741 |
| Long mix: useful slot share with no queue | 0.7897 |
| Long mix: useful slot share at that cap | 0.8324 |
| Long mix: timeout share at largest cap | 0.3678 |
| Request timeout (ticks) | 150 |
| Interval between request bursts (ticks) | 8 |

- For the short synthetic output mix, goodput rose from 1.822 requests per tick with no queue to 2.249 at a cap of 16 requests, the smallest cap within 1% of the sweep best. Useful slot share went from 0.803 to 0.993.
- For the short mix, a very deep queue hurt. At a cap of 512, goodput fell to 1.213 and the timeout share rose to 0.662, with average wait reaching 140.0 ticks against a 150 tick timeout.
- For the long synthetic output mix, the smallest cap within 1% of best goodput was only 4 requests, with goodput 0.574 per tick and useful slot share rising from 0.790 to 0.832.
- For the long mix, deeper queues raised the timeout share to 0.368 at caps of 128 and above, while goodput slipped to 0.553 per tick.
- In both mixes the busy share reached 1.000, so in this toy a full batch did not by itself mean the slots were doing useful work.

## Limits

- This is a toy engine run on synthetic data that the code generates (lognormal output lengths), not the paper's data, engine or workloads.
- The output shows a single run per setting with no repeated seeds or error bars, so small differences between neighboring caps may be noise.
- It illustrates the idea from the paper and is not a test of the paper's method or results.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
