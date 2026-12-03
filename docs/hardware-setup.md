# Hardware Setup

Hardware is optional for the majority of MICA. The core experiments use
deterministic synthetic data and a desktop CPU. This page documents the
reference boards, wiring conventions and measurement setup used when an
experiment is promoted from `desktop` to `hardware`.

> MICA does not claim that a desktop result transfers to a microcontroller.
> Every hardware result records the exact board, clock, runtime, compiler and
> measurement method in the result JSON.

## Reference boards

| Board | SoC / core | Clock | Memory | Why it is used |
|---|---|---|---|---|
| Arduino Nano 33 BLE Sense | nRF52840, Cortex-M4F + FPU | 64 MHz | 256 KB RAM, 1 MB flash | TFLM, CMSIS-NN, onboard IMU/mic |
| ESP32-S3-DevKitC | Xtensa LX7 dual core | 240 MHz | 512 KB SRAM, external PSRAM optional | ESP-NN, streaming, Wi-Fi OTA |
| STM32 Nucleo-F411RE | STM32F411, Cortex-M4F | 100 MHz | 128 KB RAM, 512 KB flash | Deterministic bare-metal timing |
| Raspberry Pi Pico | RP2040, dual Cortex-M0+ | 133 MHz | 264 KB SRAM, 2 MB flash | Portable C kernels, dual-core |
| Desktop / CI | x86-64 or ARM64 | variable | host | Reference behaviour only |

These boards are common and inexpensive, but buying one is not required to use
MICA. A board is only needed to reproduce hardware-labelled results.

## Logic levels and wiring

Most reference boards use 3.3 V I/O. Do not connect 5 V sensors or signals
directly.

| Bus | Pins | Notes |
|---|---|---|
| I2C | SDA, SCL, GND | 3.3 V pull-ups; keep wires short at 400 kHz |
| SPI | SCK, MOSI, MISO, CS, GND | One CS per device; mind clock polarity |
| UART | TX→RX, RX←TX, GND | 115200 baud is a common default; never connect 5 V TX to a 3.3 V RX |
| ADC | analogue input, GND, reference | Input must stay within the board's ADC range |

### Example: I2C IMU (MPU-6050 class)

```text
Board 3V3  ── VCC
Board GND  ── GND
Board SDA  ── SDA
Board SCL  ── SCL
```

Use level shifting if the module is not 3.3 V tolerant. Verify the device
address with an I2C scan before writing acquisition code. The domain 09
experiment documents the calibration procedure and noise measurements.

### Example: UART capture

```text
Board TX ── USB-UART RX
Board RX ── USB-UART TX
Board GND ── USB-UART GND
```

Use a 3.3 V USB-UART adapter. The serial log parser in `tools/serial-log-parser`
expects one structured record per line; its README defines the format.

## Power measurement

Energy claims require a measurement, not a datasheet estimate. Two practical
options:

1. **Low-side shunt with an INA219/INA226.** Insert a small shunt resistor in
   the board's ground path, measure bus voltage and shunt current, and integrate
   power over time. This is inexpensive and adequate for millisecond-scale
   inference energy if the sampling rate and shunt value are documented.
2. **Dedicated power profiler.** A commercial tool is optional; if used, record
   its model, sample rate and range. MICA does not require one.

Safety and accuracy notes:

- Keep the shunt small enough not to disturb the supply (for example 0.1 Ω for
  tens of milliamps; calculate the drop).
- Measure the board supply, not the debugger's 3.3 V rail unless that is what
  you intend to characterise.
- Account for the measurement instrument's own consumption.
- Record the supply voltage, temperature and CPU clock.
- Distinguish **active energy per inference** from **average energy including
  sleep**. Both are useful; they are not interchangeable.
- Use enough samples to report a distribution and integrate energy over whole
  duty cycles.

## Timing measurements

For firmware latency, prefer a hardware timestamp:

- Toggle a GPIO at inference start and end; capture with a logic analyser or
  oscilloscope.
- Or read a free-running hardware timer with known tick rate.
- Include the cost of the timestamping mechanism in the documented method.
- Report cold start separately from steady state.
- Record the compiler optimisation level and whether the model is in flash or
  RAM.

Desktop timing is never a substitute. Python overhead alone can exceed an MCU
inference by orders of magnitude.

## Debugging and recovery

- Keep a serial console available during endurance and fault-tolerance tests.
- Use a watchdog in every long-running firmware experiment, with a documented
  timeout and reset reason capture.
- For brownout tests, use a programmable supply or a controlled load; never
  short the supply.
- Capture reset cause registers where the platform supports them.

## Reproducing a hardware result

A hardware result is only publishable when it records:

1. Board and silicon revision.
2. CPU and clock frequency.
3. Framework/runtime and exact version or commit.
4. Compiler and optimisation flags.
5. Model file digest, input shape and preprocessing.
6. Number of iterations, warm-up policy and measurement method.
7. Supply voltage, ambient temperature and any active peripherals.
8. The raw measurements, not only the summary.

Use the `hardware` measurement kind. `mica.results.capture_environment` refuses
to write a hardware result missing required provenance fields.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| Board not detected | USB cable is charge-only, missing driver, or port in use |
| I2C scan finds nothing | Wrong pins, missing pull-ups, 5 V device, common ground missing |
| Garbage on UART | Baud mismatch, floating RX, wrong logic level |
| Brownout during inference | Insufficient supply current; add decoupling and check regulator |
| Results differ from desktop | Expected: preprocessing mismatch, quantisation, float behaviour, compiler flags |
| Watchdog resets during long runs | Inference exceeds timeout or a task starves the watchdog |

Record the failure as a result too. Negative results and recovery behaviour are
valuable engineering evidence.
