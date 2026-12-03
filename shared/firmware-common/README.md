# Firmware Common

Portable C and C++ helpers shared by embedded examples. The goal is to keep a
single implementation of fixed-point primitives, measurement hooks and
serial-record formatting instead of copy-pasting them into each board project.

## Planned contents

| File | Purpose |
|---|---|
| `mica_fixed.h/.c` | Q-format types, saturating multiply-accumulate, rounding helpers |
| `mica_measure.h/.c` | Cycle-counter and GPIO timestamp hooks with platform shims |
| `mica_serial.h/.c` | Newline-delimited result records over UART |
| `mica_arena.h/.c` | Bump allocator with alignment and peak-watermark tracking |
| `mica_watchdog.h/.c` | Portable watchdog interface |

## Constraints

- C11, no dynamic allocation in core primitives.
- No dependency on a specific RTOS or HAL; platform hooks are separate files.
- Every primitive has a host-side unit test compiled with the same source.
- Optimisation-specific code is guarded and documented; the reference path is
  always available.
- Vendor kernels (CMSIS-NN, ESP-NN) are integrated behind a narrow interface and
  never silently replace the reference implementation.

## Status

Implemented with the Phase 3 embedded integration. Until then this directory
contains documentation only; it is not a placeholder for fake code.
