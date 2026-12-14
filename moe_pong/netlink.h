/* netlink.h -- W5100S setup and the one-slot mailboxes between the two cores.
 *
 * Rule for every board: core 1 owns the W5100S (all socket calls happen
 * there); core 0 never touches SPI. The cores exchange data only through
 * the BallQueue in pong.c (ball handover, never dropped) and the Mailbox
 * below (newest value wins).
 */
#ifndef NETLINK_H
#define NETLINK_H

#include <stdbool.h>
#include <stdint.h>

/* Bring up SPI + W5100S with IP/MAC 192.168.11.<id>, 00:08:DC:12:34:<id>,
 * and set the retransmission registers from policy.h. Blocking; call from
 * main() before VGA and before core 1 starts. */
void net_init(uint8_t id);

/* Open UDP socket `sock` bound to `port`. Returns false on failure. */
bool net_open_udp(uint8_t sock, uint16_t port);

/* ip = 192.168.11.<id> */
void net_ip(uint8_t id, uint8_t ip[4]);

/* ---- Mailbox: one slot, the writer always overwrites ------------------
 * For data where only the newest value is useful (state, status, expert
 * request/reply). A sequence lock keeps the reader from seeing a half-
 * written value: the writer makes seq odd, copies, makes it even again;
 * the reader retries if seq was odd or changed during its copy.
 * One writer core and one reader core per mailbox. */
#define MBOX_MAX 140

typedef struct {
    volatile uint32_t seq;     /* even = stable, odd = being written; 0 = never written */
    uint8_t data[MBOX_MAX];
} Mailbox;

void     mbox_write(Mailbox *m, const void *src, uint32_t n);
uint32_t mbox_read(Mailbox *m, void *dst, uint32_t n);   /* returns the seq it read */

/* True if a value newer than *last_seen is waiting; doesn't consume it. */
static inline bool mbox_has_new(const Mailbox *m, uint32_t last_seen)
{
    uint32_t s = m->seq;
    return s != last_seen && (s & 1u) == 0 && s != 0;
}

#endif
