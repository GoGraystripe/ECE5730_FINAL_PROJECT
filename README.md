# ECE5730_FINAL_PROJECT
This is the working repository for our final project in ECE 5730. 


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
