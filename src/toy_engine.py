"""Toy continuous-batching engine with a bounded local queue.

This is a toy illustration on synthetic data. It is not a model of any real
serving system. Inspired by Novotny et al., Cap-and-Track: Optimizing LLM
Inference Request Dispatch Across Shifting Capacity (arXiv:2611.24891).

Toy setup (every number here is this toy's own choice):
- The engine has SLOTS decode slots. Each running request decodes one token
  per tick. Its output length is drawn at admission and is never shown to
  the dispatcher.
- Behind the slots sits a local engine queue that holds at most `cap`
  requests. An offered request is admitted only while running plus queued
  is below SLOTS + cap. Otherwise it is refused and stays in an outside
  backlog for a later retry. The backlog is assumed never to run dry, so a
  retried request looks the same as a new one.
- A dispatcher offers a fixed burst every DISPATCH_EVERY ticks. The burst is
  set OVERSUPPLY times above the engine's nominal throughput, so the engine
  is always saturated.
- The timeout clock starts at engine admission. A request that can no longer
  finish within TIMEOUT ticks of admission is dropped from the queue or
  cancelled in its slot. Slot time spent on it is wasted.

Random numbers come from the standard library's random.Random with a fixed
seed, so runs are deterministic and no third-party package is needed.
"""

import math
import random
from collections import deque

SLOTS = 32            # decode slots in the toy engine
TIMEOUT = 150         # ticks allowed from engine admission to completion
DISPATCH_EVERY = 8    # the dispatcher offers a burst every this many ticks
OVERSUPPLY = 1.5      # offered rate relative to nominal engine throughput
TICKS = 12000         # simulated ticks per run
WARMUP = 2000         # ticks ignored before measuring


def mean_length(median, sigma):
    """Mean of the toy lognormal output length (in tokens, one per tick)."""
    return median * math.exp(0.5 * sigma ** 2)


def simulate(cap, median, sigma, seed):
    """Run one toy engine with local queue cap `cap` on synthetic requests.

    Returns a dict of measured quantities over the post-warmup window.
    Goodput is in completed-in-time requests per tick. All shares are
    fractions in [0, 1] by construction, and this function checks that.
    """
    rng = random.Random(seed)
    mu = math.log(median)
    burst = math.ceil(OVERSUPPLY * SLOTS / mean_length(median, sigma)
                      * DISPATCH_EVERY)
    running = []      # each item: [remaining tokens, admit tick, tokens done]
    queue = deque()   # each item: (admit tick, output length)
    offered = refused = good = timeouts = 0
    busy_slot_ticks = 0
    useful_slot_ticks = 0
    wait_sum = 0
    wait_count = 0
    measured = TICKS - WARMUP

    for t in range(TICKS):
        on = t >= WARMUP

        # 1. Dispatch a fixed burst. The engine admits what fits under its cap.
        if t % DISPATCH_EVERY == 0:
            free = max(0, SLOTS + cap - len(running) - len(queue))
            n_in = min(burst, free)
            for _ in range(n_in):
                length = math.ceil(rng.lognormvariate(mu, sigma))
                queue.append((t, max(1, length)))
            if on:
                offered += burst
                refused += burst - n_in

        # 2. Drop queued requests that could not finish in time even if they
        #    started now (a start at tick t finishes at age t + 1 - admit or
        #    later).
        while queue and t + 1 - queue[0][0] > TIMEOUT:
            queue.popleft()
            if on:
                timeouts += 1

        # 3. Fill free slots from the local queue, oldest first.
        while len(running) < SLOTS and queue:
            admit, length = queue.popleft()
            if on:
                wait_sum += t - admit
                wait_count += 1
            running.append([length, admit, 0])
        if on:
            busy_slot_ticks += len(running)

        # 4. Decode one token per running request.
        keep = []
        for req in running:
            req[0] -= 1
            req[2] += 1
            age = t + 1 - req[1]
            if req[0] == 0:
                # Finished. The cancel branch below removes requests at age
                # TIMEOUT, so age <= TIMEOUT here.
                if on:
                    good += 1
                    # Count only slot-ticks inside the measured window.
                    useful_slot_ticks += min(req[2], t + 1 - WARMUP)
            elif age >= TIMEOUT:
                # Cannot finish within TIMEOUT any more, so cancel it.
                if on:
                    timeouts += 1
            else:
                keep.append(req)
        running = keep

    capacity_slot_ticks = SLOTS * measured
    out = {
        "goodput": good / measured,
        "busy_share": busy_slot_ticks / capacity_slot_ticks,
        "useful_share": useful_slot_ticks / capacity_slot_ticks,
        "timeout_share": timeouts / max(1, good + timeouts),
        "refusal_share": refused / max(1, offered),
        "mean_wait": wait_sum / max(1, wait_count),
    }
    # Sanity checks: useful slot time is part of busy slot time, which is
    # part of total slot time. Count-based shares are bounded too.
    assert 0.0 <= out["useful_share"] <= out["busy_share"] + 1e-12
    assert out["busy_share"] <= 1.0 + 1e-12
    assert 0.0 <= out["timeout_share"] <= 1.0
    assert 0.0 <= out["refusal_share"] <= 1.0
    return out
