# ECE 5730 Final Project: four-Pico MoE Pong

C firmware for 4x Raspberry Pi Pico 2 (`PICO_BOARD=pico2`), Pico SDK 2.3.1, CMake + Ninja.
Ludvig (luddefell) works on it alone now and owns the design; Claude Code writes most of the
implementation. Ludvig must be able to defend every design decision in an interview.

## System
- 4x Pico 2, hand-wired W5100S Ethernet HATs (spi1, see README), unmanaged switch, UDP, VGA.
- **Human Pico (.2)**: left VGA, pot paddle, Spencer's physics. Sends state every frame to the AI Pico (port 5001). Ball handover on 5000.
- **AI Pico (.3)**: right VGA. MoE trunk + router + head, expert E0 (0 bounces) local. E1/E2 requested on 5002, **pipelined one frame**; no reply by next frame -> run that expert locally (fallback).
- **Expert-1 (.4)**: E1 (1 bounce). **Expert-2 (.5)**: E2 (2-3 bounces). No VGA.
- Physics = Spencer's `pi4/pong_ethernet.c` @ `53405c5`. Model `ml/runs/spencer/sp_B_w4_s0`, `MAX_OFFSET 44` (10 px ball).
- Ball coloured by the expert in charge (E0 red, E1 yellow, E2 cyan) on both screens; white box = fallback.

## Where things are
- `moe_pong/`: the firmware. `protocol.h` (packets), `policy.h` (timeouts), `netlink.c` (W5100S + core-to-core mailboxes), `pong.c` (both game boards), `ai.c` (MoE driver), `selftest.c` (golden test at boot), `expert_main.c`.
- `ml/`: training pipeline (Python). `ml/c/` is the exported model; `moe_pong` compiles it from there. Regenerate with `ml/pongml/split/export.py`, never edit `moe_weights.h` / `moe_golden.h` by hand.
- `pi4/pong_ethernet/`: Spencer's 2-player game, the known-good fallback. Leave it unchanged.
- `tools/`: `build.ps1`, `flash.ps1 -Role ai|human|e1|e2|all`, `monitor.ps1 [-Seconds N]`, `boards.ps1`; `boards.json` maps role -> USB serial.
- `DECISIONS.md`, `METRICS.md`: decision log and measured numbers.

## Build and flash (on this PC)
- Toolchain from the Pico VS Code extension in `~/.pico-sdk`. `tools\build.ps1` builds all four into `moe_pong\build`.
- `tools\flash.ps1` uses picotool with `-f` (reboot into BOOTSEL over USB). If a board has no USB stdio, Ludvig holds BOOTSEL.
- `tools\monitor.ps1` logs every board's USB serial `STAT`/`INFO` lines to `logs\`.
- Keep the repo at a short path (Windows 260-char limit broke the WIZnet submodule clone before). `git config core.longpaths true` is set.

## Workflow: decide -> generate -> defend
1. Before any non-trivial change, give Ludvig a short decision brief: 2-3 options, trade-offs, a recommendation. He chooses. Don't pick architecture for him.
2. Write the code to his choice.
3. Give a 5-line "what this does and why" summary plus 2 interview questions. Wait for his answers before moving on.
4. Add the decision to `DECISIONS.md` in his words: decision, alternatives, why, result.
Exception: if he says "one-shot", build it, but mark every decision you made "proposed" in `DECISIONS.md`.

## Ludvig writes by hand (keep this tiny)
- Packet structs and byte layout (`moe_pong/protocol.h`): the protocol he defends.
- Timeout/fallback values (`moe_pong/policy.h`).
Claude writes everything else. Don't change those two files without asking; say what and why.

## Decisions Ludvig owns (ask, never assume)
UDP vs other transport, packet layout, frame rate/timing budget, which experts run where,
bounce-count split, fallback behavior, memory placement (SCRATCH_X), physics constants,
retrain vs change C, what metrics count as "working".

## Milestones
0 map boards -> 1 UDP RTT per link -> 2 per-frame state Human->AI -> 3 MoE on AI Pico matches golden
-> 4 remote experts + fallback -> 5 playable, coloured by expert.

## Evidence
`METRICS.md`: RTT, packet loss, inference us (trunk/router/expert/head), fallback rate, AI miss rate
per expert, expert usage share. Remind Ludvig to record numbers at each milestone. Only measured
numbers go in; never estimate or invent one.

## Firmware rules
- Core 1 owns the W5100S; core 0 never calls the socket API. Cores share data only via `BallQueue` / `Mailbox`.
- Keep ISRs and protothreads non-blocking. No `printf` or `sleep_*` inside ISRs.
- Packet structs are packed: copy floats to aligned buffers before FPU math.
- Don't touch `.vscode/` or the `sdkVersion` block in CMakeLists unless asked.
- Each project vendors `VGA/`, `pt_cornell_rp2040_v1_4.h`, `pico_sdk_import.cmake`. Don't dedupe.
- `WIZnet-PICO-C` is a submodule (Spencer's fork). Don't edit it.
- Say "builds clean" until a board has run it; "works" only with serial/screen evidence.

## Git and credit
- Commits authored as `luddefell <lnf33@cornell.edu>`. No `Co-Authored-By` or Claude attribution lines.
- Work on branches; don't push unless asked.
- README keeps an honest AI-usage section: Ludvig designed the system and made the decisions, AI generated most of the implementation.
- Credit Spencer and Otto for their parts (Ludvig writes the credits).
- Keep this file under ~100 lines.
