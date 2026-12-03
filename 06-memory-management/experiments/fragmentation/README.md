# Arena Fragmentation: First-Fit vs Best-Fit

## Objective

Show why a memory budget equal to the observed peak live bytes can still fail.
Two placement policies are compared on the same deterministic trace, and a
hand-built adversarial trace isolates the case where one policy fails and the
other succeeds with identical total free memory.

## Background

An arena allocator serves variable-size tensors from one contiguous region. When
a tensor is freed, its space becomes a hole. A later request needs a **single**
free block large enough, not merely enough total free bytes. External
fragmentation is the gap between total free memory and the largest usable block.

- **First-fit** scans free blocks in address order and takes the first adequate
  one. It is fast but can split a large block for a small request.
- **Best-fit** takes the smallest adequate block. It preserves large blocks but
  must search the list and can leave many tiny unusable fragments.

Coalescing adjacent free blocks is essential in both policies; without it, even
a simple sequence of frees leaves permanently unusable space. The allocator in
this experiment coalesces on every free.

## Method

| Item | Value |
|---|---|
| Allocator | deterministic first-fit/best-fit with coalescing |
| Alignment | 8 bytes |
| Random trace | 200 operations, 40% free probability, 8–128-byte requests |
| Capacity sweep | 1.0×, 1.25×, 1.5×, 2.0×, 3.0× observed peak live bytes |
| Adversarial trace | 72-byte arena, three initial blocks, two frees, two requests |
| Seed | 2026 |

The random trace is generated once from the seed; every capacity and policy sees
the same operations. Capacity is rounded up to a 64-byte multiple. Failed
allocations are counted; a later free of a never-allocated block is skipped
rather than counted as a second failure.

The adversarial trace is:

```text
capacity 72
alloc a=40, x=8, b=20   (aligned to 24)
free a, free b          -> holes 40@0 and 24@48
alloc c=18 (aligned 24)
alloc d=30 (aligned 32)
```

First-fit gives `c` the 40-byte hole, leaving 16 bytes, and then cannot satisfy
`d`'s 32-byte request. Best-fit gives `c` the exact 24-byte hole and `d` fits in
the 40-byte hole. Total free memory was identical.

## How to run

```bash
python -m mica run memory-management --experiment fragmentation
```

Runtime is under a second. Outputs `results/latest.json`, `results/metrics.csv`,
`results/figures/failures-vs-capacity.png` and
`results/figures/fragmentation-vs-capacity.png`.

## Results

Measured 2026-12-03, run `20261203T111652Z-f802e0df`, desktop simulation,
Python 3.14.7.

### Random trace

The unbounded trace has a peak live demand of **1,816 bytes**. Capacity is
rounded to a 64-byte multiple.

| Capacity | Multiple of peak | First-fit failures | Best-fit failures | First-fit high-water | Best-fit high-water | First-fit fragmentation | Best-fit fragmentation |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,856 | 1.00× | 1 | 1 | 1,848 | 1,832 | 0.68 | 0.68 |
| 2,304 | 1.25× | 0 | 0 | 1,896 | 1,880 | 0.32 | 0.29 |
| 2,752 | 1.50× | 0 | 0 | 1,896 | 1,880 | 0.18 | 0.17 |
| 3,648 | 2.00× | 0 | 0 | 1,896 | 1,880 | 0.10 | 0.09 |
| 5,504 | 3.00× | 0 | 0 | 1,896 | 1,880 | 0.05 | 0.05 |

### Adversarial trace

| Policy | Failures | High-water | Final live | Fragmentation |
|---|---:|---:|---:|---:|
| First-fit | 1 | 72 | 32 | 0.40 |
| Best-fit | 0 | 72 | 64 | 0.00 |

Observations:

- **Peak live bytes is a lower bound, not a capacity recommendation.** At a
  capacity of 1,856 bytes — slightly above the 1,816-byte peak demand — both
  policies fail one allocation. A 1.25× margin is enough for this trace.
- **Best-fit leaves a slightly lower high-water mark** (1,880 vs 1,896 bytes)
  and lower fragmentation at every capacity. The difference is small on random
  traffic; policy choice is not a substitute for headroom.
- **Placement policy can be the difference between success and failure.** In the
  adversarial trace, first-fit splits the large hole and fails; best-fit uses
  the exact-fit hole and succeeds. Both have 72 bytes of arena and the same
  total free memory at the decision point.
- **Fragmentation persists after frees unless coalescing is implemented.** The
  measured fragmentation falls as capacity grows because there are fewer holes,
  not because the allocator learns.
- **These are simulated offsets and counts.** No target heap or SRAM was
  measured.

## Limitations

- The random trace is one seed and one size distribution. Different request
  patterns can favour first-fit.
- The allocator has no metadata overhead, no compaction, no per-block headers
  and no thread safety. Real allocators pay for all of these.
- Best-fit's lower fragmentation comes with a longer free-list search; the
  experiment measures placement, not allocator latency.
- Capacity is a hard limit. A real system also has stack, static buffers and
  DMA buffers competing for the same SRAM.
- The adversarial trace is deliberately constructed. It demonstrates a
  possibility, not the expected outcome of a policy on real workloads.
- Alignment is fixed at 8 bytes; larger alignment or heterogeneous dtypes change
  the free-block sizes and the results.

## References

1. Wilson et al., *Dynamic Storage Allocation: A Survey and Critical Review*,
   University of Texas at Austin, 1995.
2. Knuth, *The Art of Computer Programming, Volume 1*, first-fit and best-fit
   allocation.
3. MICA [`src/mica/memory.py`](../../../src/mica/memory.py) (allocator and
   simulation).
4. MICA [`docs/benchmark-methodology.md`](../../../docs/benchmark-methodology.md).
