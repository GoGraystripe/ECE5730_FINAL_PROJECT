# Design decisions

Each entry: the decision, the alternatives, why, and the result once measured.
**Status:** *chosen* = Ludvig decided. *proposed* = Claude picked it during the one-shot build
(2026-12-14); Ludvig confirms or changes it and rewrites the "why" in his own words.

---

## D1. Remote experts are pipelined across frames — *chosen*
- **Decision:** at frame t the AI Pico runs trunk + router and, if E1/E2 is in charge, sends the request.
  At frame t+1 it uses the reply (or computes the expert locally if none came). E0 is never delayed.
- **Alternatives:** wait inside the frame with a ~4 ms deadline (no extra delay, but the frame waits on the network).
- **Why:** the game loop never waits on Ethernet; the deadline becomes a whole frame (16.7 ms).
- **Cost:** a remote expert's move reaches the paddle one frame later than in training.
- **Result:** _pending (compare AI miss rate per expert, METRICS.md)._

## D2. Ball coloured by expert on both screens — *chosen*
- **Decision:** the AI Pico sends a 4-byte status packet {seq, cur, fallback} to the Human Pico every frame (port 5001).
- **Alternatives:** colour only on the AI screen (no extra packet).
- **Why:** the router keeps working (and switching) while the ball is on the human screen; the audience should see it.
- **Result:** _pending._

## D3. Model: `sp_B_w4_s0` on Spencer's physics — *proposed*
- **Decision:** deploy `ml/runs/spencer/sp_B_w4_s0` (router B, width-4 experts, hysteresis 0.1).
- **Alternatives:** `B_w4_s2` (old physics: 12 px ball, faster serve), other `sp_` seeds.
- **Why:** trained on exactly `pong_ethernet.c @ 53405c5`; 1.5 % AI miss in simulation; clean bounce split
  (E0 98 % of 0-bounce frames, E1 99 % of 1-bounce, E2 95-100 % of 2-3-bounce); all three experts used (24/43/32 %).
  `sp_B_w4_s1` misses less (0.0 %) but splits by direction, not bounces, which breaks the 3-board story.
- **Note:** `MAX_OFFSET` is 44 with the 10 px ball, not 45.
- **Result:** _pending (golden test, live miss rate)._

## D4. UDP, one port per kind of traffic, no type byte — *proposed*
- **Decision:** 5000 ball, 5001 state/status, 5002 expert. Each on its own W5100S socket. Receivers check exact length.
- **Alternatives:** TCP; one port with a type byte.
- **Why:** real-time data: a late packet is worthless, so TCP's retransmission and head-of-line blocking only hurt.
  The W5100S has 4 hardware sockets, so a socket per traffic kind is free and the receive thread knows what it reads.
- **Result:** _pending._

## D5. Byte order: game packets big-endian, expert packets raw little-endian structs — *proposed*
- **Decision:** ball/state/status packed by hand, big-endian (like Spencer's ball packet). Expert request/reply are
  packed C structs: u32 seq + raw IEEE-754 floats.
- **Alternatives:** everything big-endian (33 byte swaps per expert packet).
- **Why:** both ends of the expert link are RP2350s, so raw floats arrive bit-identical. That makes VERIFY possible:
  the remote output must equal a local recomputation exactly.
- **Result:** _pending (verify_bad must be 0)._

## D6. Packet layouts — *proposed* (`moe_pong/protocol.h`, Ludvig's to own)
- Ball 7 B (unchanged). State 13 B: seq u16, flags u8, x, y (Q.5 i16), vx, vy (Q.11 i16), paddle_y u16.
  Status 4 B: seq u16, cur u8, flags u8. Expert request 136 B: seq u32, h[32] f32, paddle f32. Reply 132 B: seq u32, out[32] f32.
- **Why:** state x fits 16 bits because it's the human screen only (≤ 640 px x 32 = 20480); the AI Pico adds 640 px for
  its own screen in 32 bits (full field 1280 x 32 = 40960 overflows i16). seq counts lost state packets and matches expert replies.
- **Result:** _pending._

## D7. Fallback and "expert down" — *proposed* (`moe_pong/policy.h`, Ludvig's to own)
- **Decision:** no reply by next frame -> compute that expert locally (all weights are in the AI Pico's flash).
  3 fallbacks in a row -> mark that expert down for 1 s (run it locally, don't send), then retry.
- **Alternatives:** skip the expert (use E0 or the last move); keep sending every frame.
- **Why:** the paddle never freezes and the move is the same the remote board would have given. Marking down avoids
  a 40 ms `sendto()` stall on core 1 every frame while a cable is out.
- **Result:** _pending (unplug test)._

## D8. W5100S retry registers: RTR 20 ms, RCR 1 — *proposed*
- **Decision:** `sendto()` to a missing board gives up after about 40 ms instead of the default ~1.8 s.
- **Why:** the library's `sendto()` busy-waits for SEND_OK or TIMEOUT (ARP). On a quiet LAN, ARP replies in well under 1 ms.
- **Result:** _pending._

## D9. Ball between screens / lost state packet: dead-reckon — *proposed*
- **Decision:** when the AI Pico has no fresh position (ball on the wire, packet lost or late), it advances the last
  state by its velocity.
- **Alternatives:** repeat the last state (the model would see a frozen ball, which never happens in training).
- **Why:** training is one continuous 1280 px field; dead-reckoning is the closest input to that.
- **Result:** _pending (dead_reckon count per second)._

## D10. Core split and mailboxes — *proposed*
- **Decision:** core 0 = game, drawing, MoE; core 1 = every W5100S call. Ball handover keeps Spencer's lossless
  `BallQueue`; everything else uses a one-slot seqlock mailbox where the newest value wins.
- **Why:** core 0 can never block on SPI/Ethernet. Only the newest state matters, so an old one is overwritten, not queued.
- **Result:** _pending._

## D11. Golden test and link test run at boot on the AI Pico — *proposed*
- **Decision:** 3,600 recorded PyTorch frames through `moe.c` on the Pico's FPU (two passes), then 300 dummy requests
  to each expert board. Results repeat in the `INFO` lines every 5 s.
- **Alternatives:** a separate `test_moe` firmware (one more flash per test).
- **Why:** one flash per board; every boot re-proves the model and the links.
- **Result:** _pending._

## D12. Weights in flash, not SCRATCH_X — *proposed*
- **Decision:** all weights are `static const` (flash, XIP-cached). SCRATCH_X placement left for later.
- **Why:** measure first; the whole model is expected to take well under a frame.
- **Result:** _pending (us_trunk / us_exp in METRICS.md)._

## D13. Frame rate unchanged (VGA vsync, 60 Hz) — *proposed*
- **Why:** the model was trained frame by frame on this physics; changing the frame rate changes the game.
