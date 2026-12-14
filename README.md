# ECE5730_FINAL_PROJECT
This is the working repository for our final project in ECE 5730. 

# Four-Pico MoE Pong (`moe_pong/`)
A human plays Pong across two VGA screens against an AI paddle. The AI is a small
mixture-of-experts network split over four Raspberry Pi Pico 2 boards that talk UDP
over WIZnet W5100S Ethernet through a switch:

| Board | IP | Runs |
|---|---|---|
| Human Pico | 192.168.11.2 | left screen, slide-pot paddle; sends ball/paddle state every frame |
| AI Pico | 192.168.11.3 | right screen; MoE trunk, router, head and expert E0 (0 wall bounces left) |
| Expert-1 Pico | 192.168.11.4 | expert E1 (1 bounce left) |
| Expert-2 Pico | 192.168.11.5 | expert E2 (2-3 bounces left) |

The ball's colour shows the expert in charge: red E0, yellow E1, cyan E2. A white box around
it means that frame's remote expert didn't answer in time and the AI Pico computed it itself.
The model (`ml/`, trained on laptop, run `sp_B_w4_s0`) uses exactly the game physics in
`pi4/pong_ethernet/pong_ethernet.c`. Design choices: `DECISIONS.md`. Measurements: `METRICS.md`.

## Build and flash (Windows, Pico VS Code extension installed)
```powershell
powershell -File tools\build.ps1            # all four firmwares -> moe_pong\build
powershell -File tools\boards.ps1           # COM port + USB serial of each connected Pico
# put each board's USB serial in tools\boards.json (human, ai, e1, e2), then:
powershell -File tools\flash.ps1 -Role all
powershell -File tools\monitor.ps1          # STAT/INFO lines from every board, logged to logs\
```
Every board prints one `STAT` line per second over USB serial. The AI Pico also runs a golden
test of the model (3,600 recorded frames) and a link test to both expert boards at boot, and
repeats the results in `INFO` lines every 5 s.

## How AI was used
I (Ludvig) designed the system and made the design decisions; AI (Claude Code) generated most
of the implementation: the training pipeline in `ml/`, the C export, the `moe_pong` firmware and
the tools. Decisions Claude proposed during implementation are marked *proposed* in
`DECISIONS.md` until I confirm them.

## Credits
_To be written by Ludvig: Spencer's and Otto's parts._


# Possible ideas and threads
- Scheduler
- Boot code?
- Networking switch?
- Slime mold visaulizer
- Gravity
- Pong
    - Machine learning model playing pong
    - Boot code to keep track of score
- Someone needs to work on the video
- tiny demo

# Pinout: WIZnet Ethernet HAT (hand-wired)
The Ethernet HAT is **not** plugged on top of the Pico. It is wired by hand so its
SPI moves off GP16–21 (which the VGA output uses) onto GP10–15, using the Pico's
**spi1** peripheral.

Lay the HAT beside the Pico, both with USB at the top, so the HAT's right-hand
header faces the Pico's left-hand header (Pico pin 20 next to HAT pin 21). The
mapping below keeps the jumpers short on that layout (SCK, MOSI, MISO have to be
on spi1 SCK/TX/RX pins, so they can't all go straight across).

Wire each HAT pin (labeled with its old GPIO number) to the new Pico pin:

| Signal    | HAT pin (label / physical) | Pico pin (GPIO / physical) | Notes |
|-----------|----------------------------|----------------------------|-------|
| Interrupt | GP21 / 27                  | **GP10 / 14**              | optional: current code polls, doesn't use it |
| Reset     | GP20 / 26                  | **GP13 / 17**              | required: code resets the chip at startup |
| MOSI      | GP19 / 25                  | **GP11 / 15**              | spi1 TX |
| SCK       | GP18 / 24                  | **GP14 / 19**              | spi1 SCK |
| GND       | GND / 23                   | GND / 18                   | sits straight across |
| CS        | GP17 / 22                  | **GP15 / 20**              | driven as a normal GPIO |
| MISO      | GP16 / 21                  | **GP12 / 16**              | spi1 RX (only spi1 RX pin in this range) |
| 3.3 V     | 3V3 / 36                   | 3V3(OUT) / 36              | **not** pin 37 (3V3_EN — grounding it cuts power) |
| GND       | GND / 38                   | GND / 38                   | a second GND (e.g. pin 3) is recommended |

Minimum to work: 7 wires (everything except Interrupt).

## Other pins in use (same Pico)
| GPIO   | Used for |
|--------|----------|
| GP16–21 | VGA: Hsync, Vsync, Green lo, Green hi, Blue, Red (unchanged) |
| GP28   | Slide pot (ADC 2) |
| GP2    | Button |
| GP25   | Onboard LED |

## Code change needed
The WIZnet pins are set in `WIZnet-PICO-C/port/ioLibrary_Driver/inc/wizchip_spi.h`,
in the `#else` block (the one used by the Ethernet HAT):
- `SPI_PORT` must be `spi1` (GP8–15 only connect to spi1)
- `PIN_SCK` 14, `PIN_MOSI` 11, `PIN_MISO` 12, `PIN_CS` 15, `PIN_RST` 13, `PIN_INT` 10
- `SPI_CLK` (MHz, default 10) can be lowered to 5 or 2 if jumper wires cause errors

That header lives in our fork of WIZnet-PICO-C, so the change is committed inside the
submodule first, then the submodule update is committed in this repo.

If the wiring or settings are wrong, the serial output stops at
`ACCESS ERR : VERSION != 0x51` (the Pico can't read the W5100S).
