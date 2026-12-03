# Resource Exhaustion

## Objective

Exhaust two bounded resources — a tensor arena and a fixed-capacity queue — and
check that failure is explicit, counted and recoverable. The arena scenario
allocates until `MemoryError`, then frees everything and verifies that
coalescing restores the full capacity. The queue scenario compares drop-oldest,
drop-newest and producer backpressure under sustained overload.

## Background

A resource limit is only useful if the system has a defined behaviour at the
limit. For an arena, the dangerous outcomes are silent corruption, an
uncounted failure, or a free list that cannot be reused after the pressure
passes. For a queue, the dangerous outcome is an unbounded backlog that turns
into latency or memory growth.

Three overflow policies have different contracts:

| Policy | Guarantee | Cost |
|---|---|---|
| drop-oldest | newest data is retained | oldest unprocessed work is lost |
| drop-newest | oldest data is retained | newest work is lost |
| block / backpressure | no work is lost | producer stalls and timing changes |

The right choice depends on the application. A sensor window and an alarm event
do not have the same acceptable loss.

## Method

| Item | Value |
|---|---|
| Arena capacities | 64, 128, 256, 512, 1,024 bytes |
| Arena block size | 16 bytes, 8-byte alignment |
| Arena strategies | first-fit, best-fit |
| Queue capacity | 8 items |
| Queue ticks | 200 |
| Producer / consumer | 4 offered / 3 consumed per tick |
| Policies | drop-oldest, drop-newest, block |
| Measurement | deterministic desktop simulation |

Arena recovery requires three conditions after freeing every successful
allocation: zero live bytes, no live allocation records, and one free block
equal to the full capacity.

## How to run

```bash
python -m mica run stress-fuzz-endurance --experiment resource-exhaustion
```

Runtime is under a second. Outputs `results/latest.json`,
`results/metrics.csv`, `results/figures/allocations-before-failure.png` and
`results/figures/queue-policy-outcomes.png`.

## Results

Measured 2026-12-03, run `20261203T113201Z-6303d144`, desktop simulation,
Python 3.14.7.

### Arena

Both placement strategies behave identically for equal-size blocks, as expected.

| Capacity | Strategy | Allocations before failure | Live before free | Recovered after free |
|---:|---|---:|---:|---|
| 64 B | first-fit | 4 | 64 B | yes |
| 64 B | best-fit | 4 | 64 B | yes |
| 128 B | first-fit | 8 | 128 B | yes |
| 128 B | best-fit | 8 | 128 B | yes |
| 256 B | first-fit | 16 | 256 B | yes |
| 256 B | best-fit | 16 | 256 B | yes |
| 512 B | first-fit | 32 | 512 B | yes |
| 512 B | best-fit | 32 | 512 B | yes |
| 1,024 B | first-fit | 64 | 1,024 B | yes |
| 1,024 B | best-fit | 64 | 1,024 B | yes |

All ten scenarios raised exactly one `MemoryError`, counted it, and returned to
one free block after the successful allocations were freed.

### Queue

| Policy | Produced | Delivered | Dropped | Blocked | Max depth | Final depth |
|---|---:|---:|---:|---:|---:|---:|
| drop-oldest | 800 | 600 | 195 | 0 | 8 | 5 |
| drop-newest | 800 | 600 | 195 | 0 | 8 | 5 |
| block | 605 | 600 | 0 | 195 | 8 | 5 |

Observations:

- **Failure is explicit at the arena limit.** Every over-capacity request raised
  `MemoryError` rather than returning a short buffer or wrapping an offset. The
  failure count is part of the allocator state, so the caller can distinguish a
  denied request from a programming error.
- **The arena recovers completely.** Freeing all successful allocations returns
  the free list to one block equal to the full capacity in all ten scenarios.
  That is the property a long-running system needs after a transient burst.
- **The fixed-size scenario does not test fragmentation.** Equal-size blocks
  always pack perfectly; first-fit and best-fit cannot diverge. Domain 06 has
  the mixed-size adversarial trace where policy decides success.
- **Dropping and blocking deliver the same count here.** With 800 offered and 600
  consumed, 195 items are either dropped or never produced due to backpressure,
  and five remain queued. The count is the same because the consumer rate is
  constant; the difference is **which** work survives and whether the producer
  stalls.
- **Backpressure moves the cost upstream.** The block policy loses no items but
  blocks 195 production attempts. In a real system that stall propagates to the
  sensor or network task and can cause missed deadlines, so "no drops" is not
  automatically the safest policy.
- **Max depth reached capacity in all policies.** Without a bound, the same
  offered load would have grown the backlog by one item per tick.

## Limitations

- **Simulation.** No target heap, RTOS queue, interrupt or scheduler was
  measured. The queue is a Python list, not a thread-safe ring buffer.
- The arena uses fixed-size requests, so fragmentation and alignment overhead
  are not exercised in the saturation result.
- The `block` policy models backpressure by not creating excess items; it does
  not model a blocking call, priority inversion or a watchdog.
- The producer and consumer rates are constant. Bursty traffic can fill a queue
  that is stable on average.
- The experiment measures counts, not latency or deadline misses under
  overload.
- A recovered allocator is not proof that the application state is consistent;
  callers must handle the failed request.

## References

1. Wilson et al., *Dynamic Storage Allocation: A Survey and Critical Review*,
   1995 (fragmentation and placement).
2. FreeRTOS documentation, *Queue management* (bounded queues and blocking
   semantics).
3. MICA [`src/mica/memory.py`](../../../src/mica/memory.py) (arena simulator).
4. MICA [`06-memory-management`](../../../06-memory-management/) (mixed-size
   fragmentation study).
