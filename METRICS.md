# Metrics

Only measured numbers go here, each with the date and the log it came from (`logs/session-*.log`,
not committed). Blank = not measured yet. Field names refer to the boards' USB serial lines.

Model: `sp_B_w4_s0` (simulation: 1.5 % AI miss, expert share 24/43/32 %).
Firmware: branch `moe-pong`.

## M0: boards mapped
| Role | USB serial | COM | Date |
|---|---|---|---|
| Human (.2) | | | |
| AI (.3) | | | |
| Expert-1 (.4) | | | |
| Expert-2 (.5) | | | |

## M1: UDP round trip, AI Pico <-> expert boards (`INFO linktest`)
136-byte request, 132-byte reply, 300 each, one per frame.

| Link | sent | got | late | RTT avg (us) | RTT max (us) | Date |
|---|---|---|---|---|---|---|
| AI <-> E1 (.4) | | | | | | |
| AI <-> E2 (.5) | | | | | | |

During play (`STAT role=AI`: `eN_rtt_avg`, `eN_rtt_max`, `eN_over_frame`):

| Link | RTT avg (us) | RTT max (us) | replies over one frame | Date |
|---|---|---|---|---|
| E1 | | | | |
| E2 | | | | |

## M2: state stream Human -> AI (`STAT role=AI`: `state_pps`, `state_gaps`; `role=AI_GAME`: `dead_reckon`)
| Packets/s | Lost (gaps) over run | Run length | Dead-reckoned frames/s | Date |
|---|---|---|---|---|
| | | | | |

## M3: MoE on the AI Pico (`INFO golden`, `STAT role=AI` us fields)
| Check | Value | Pass if | Date |
|---|---|---|---|
| Expert mismatches, recorded inputs | | 0 | |
| Move mismatches, recorded inputs | | ≤ 2 of 3,600 | |
| Expert mismatches, C-built inputs | | 0 | |
| Move mismatches, C-built inputs | | ≤ 2 of 3,600 | |
| `moe_step` avg / max (us) | | well under 16,667 | |
| Trunk avg / max (us) | | | |
| Router avg / max (us) | | | |
| Expert avg / max (us), local | | | |
| Head avg / max (us) | | | |
| Expert on expert board, avg / max (us) (`STAT role=E1/E2`) | | | |

## M4: remote experts + fallback (`INFO totals`, `STAT role=AI`)
| Check | Value | Pass if | Date |
|---|---|---|---|
| verify_bad (remote != local) | | 0 | |
| Fallback rate, all cables in (fallback / (remote_ok + fallback)) | | ~0 % | |
| Unplug E1: fallback count rises, game keeps running | | yes | |
| Replug E1: remote_ok resumes within (s) | | ~1 s | |

## M5: playing
| Expert | Share of frames | AI hits | AI misses | Miss rate | Date |
|---|---|---|---|---|---|
| E0 (0 bounces) | | | | | |
| E1 (1 bounce) | | | | | |
| E2 (2-3 bounces) | | | | | |
| All | | | | | |

Human misses over the same run: ___ (score on the AI screen).
