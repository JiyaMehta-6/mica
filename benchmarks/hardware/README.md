# Hardware Profiles

A hardware profile records the stable facts needed to interpret a measurement:
board, silicon, clock, memory, toolchain and measurement setup. Result JSON
duplicates the provenance for the specific run; the profile provides the fuller
context.

## Profiles

| Profile | Type | Status |
|---|---|---|
| `host-reference.json` | Desktop reference machine | Template |
| `nrf52840-nano33ble.json` | Arduino Nano 33 BLE Sense | Planned |
| `esp32s3-devkitc.json` | ESP32-S3-DevKitC | Planned |
| `stm32f411-nucleo.json` | STM32 Nucleo-F411RE | Planned |
| `rp2040-pico.json` | Raspberry Pi Pico | Planned |

## Creating a profile

Copy `_template.json`, fill every field, and record how each value was obtained
(datasheet, runtime query, measurement). Do not guess clock or memory values.
If a value is unknown, use `null` and explain why.

Profiles are not benchmark results. They contain no latency or energy claims.
