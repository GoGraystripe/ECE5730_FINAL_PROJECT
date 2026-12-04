# Handoff: Ethernet link for ECE5730 final project

_Last updated 2026-12-03._ Learning rules in `CLAUDE.md` apply: the student writes all code; Claude tutors and reviews. The student is new to networking, so explain terms the first time they come up.

## Goal
Replace the Pico-to-Pico UART link in `ECE5730_FINAL_PROJECT/uart_collision_{left,right}` with WIZnet Ethernet HATs. Today's target: two Picos exchange frames through two HATs, connected directly (no laptop needed on the link). The longer-term goal is a distributed gravity / slime-mold simulation across several Picos, where link speed matters.

## Decisions
- **Hardware:** WIZnet Ethernet HAT (W5100S) on a Pico 2 (RP2350). The students will sort out the pin conflict below.
- **Scope:** MACRAW mode on socket 0. The student builds the 14-byte Ethernet header (destination MAC, source MAC, EtherType). No IPv4, UDP or ARP for now; those can be added later.
- **Approach:** incremental. Keep the simulation code behind an interface that doesn't depend on the transport (send/receive a message), and keep the message format the same across UART, UDP and MACRAW.
- **Switch:** not needed for 2 boards (use a direct cable; check the datasheet for Auto-MDIX, or use a crossover cable). Needed for 3 or more boards.

## Key hardware facts
- The HAT uses SPI0 on GP16–19 (MISO, CS, SCK, MOSI), RST on GP20 and INT on GP21. Verify against the schematic. **This conflicts with VGA on GP16–21.**
- W5100S: MAC and PHY are on the chip, with 4 sockets and 16 KB of buffer memory. An SPI frame is an opcode (`0xF0` write, `0x0F` read), a 16-bit address (high byte first), then data. CS must stay low for the whole frame, so drive it as a GPIO.
- The version register VERR (0x0080) should read 0x51; verify in the datasheet.
- MACRAW: you write the frame starting from the destination MAC. The chip adds the preamble and CRC. Each received frame is preceded by a 2-byte length header. Payloads must be at least 46 bytes (check whether the chip pads short frames). Use EtherType 0x88B5 or 0x88B6 (reserved for local experimental use). Fields go on the wire most significant byte first; the RP2350 stores them least significant byte first.
- The SPI link, not the 100 Mbit cable, is the bottleneck. Batch data per simulation step.

## Status
- **Now:** hardware check using WIZnet's loopback example, done on the build computer (never build or flash on this machine).
  - Clone `https://github.com/WIZnet-ioNIC/WIZnet-PICO-C` with submodules, outside the project repositories.
  - In the clone's top-level `CMakeLists.txt`, set `BOARD_NAME WIZnet_Ethernet_HAT` and uncomment `set(PICO_PLATFORM rp2350)`.
  - Import the clone's top folder in the Pico extension, set the build target to `wizchip_loopback`, and flash.
  - Both boards share the hardcoded MAC `00:08:DC:12:34:56` and IP `192.168.11.2`.
  - Pass: startup info prints on USB serial, and the PHY link comes up with the cable connected to the other powered HAT.
- **Next:** Step 1 of the student's own code. A new standalone project in `ECE5730_FINAL_PROJECT/` that resets the chip and reads VERR over SPI at about 1 MHz.
- The full step plan is in Claude's memory for this project. The student asked not to see it; reveal one step at a time.

## Open questions (not yet answered by the student)
- First frame: send to the peer's MAC or to broadcast `FF:FF:FF:FF:FF:FF`?
- Splitting the simulation across Picos: by region of space, or by subset of particles?
- How the GP16–21 conflict gets resolved.

## References
- HAT documentation and schematic: https://docs.wiznet.io/Product/Open-Source-Hardware/wiznet_ethernet_hat
- W5100S datasheet v1.2.7: https://docs.wiznet.io/img/products/w5100s/w5100s_ds_v127k.pdf (errata on https://wiznet.io/products/ethernet-chips/w5100s)
- Pico-side reference: WIZnet-PICO-C `port/ioLibrary_Driver/src/wizchip_spi.c`, `inc/wizchip_spi.h`, `port/board_list.h`, `examples/loopback/wizchip_loopback.c`
- Chip-side reference: ioLibrary_Driver `Ethernet/W5100S/w5100s.{c,h}`, `Ethernet/wizchip_conf.c`, `Ethernet/socket.c` (MACRAW)
- SPI implemented with PIO: WIZnet-PICO-C `port/ioLibrary_Driver/src/wizchip_qspi_pio.pio`
