#include "netlink.h"

#include <stdio.h>
#include <string.h>

#include "pico/stdlib.h"
#include "hardware/sync.h"

/* WIZnet W5100S driver (same include order as Spencer's pong_ethernet.c) */
#include "port_common.h"
#include "wizchip_conf.h"
#include "wizchip_spi.h"
#include "socket.h"

#include "protocol.h"
#include "policy.h"

static wiz_NetInfo g_net_info = {
    .mac  = {0x00, 0x08, 0xDC, 0x12, 0x34, 0x00},   /* last byte set from id */
    .ip   = {NET_IP0, NET_IP1, NET_IP2, 0},
    .sn   = {255, 255, 255, 0},
    .gw   = {NET_IP0, NET_IP1, NET_IP2, 1},
    .dns  = {8, 8, 8, 8},
    .dhcp = NETINFO_STATIC,
};

void net_ip(uint8_t id, uint8_t ip[4])
{
    ip[0] = NET_IP0;
    ip[1] = NET_IP1;
    ip[2] = NET_IP2;
    ip[3] = id;
}

void net_init(uint8_t id)
{
    g_net_info.mac[5] = id;
    g_net_info.ip[3]  = id;

    wizchip_spi_initialize();
    wizchip_cris_initialize();
    wizchip_reset();
    wizchip_initialize();
    wizchip_check();

    network_initialize(g_net_info);

    /* Bound how long sendto() can stall when a peer is missing (ARP retries). */
    setRTR(W5100S_RTR);
    setRCR(W5100S_RCR);

    print_network_information(g_net_info);
}

bool net_open_udp(uint8_t sock, uint16_t port)
{
    return socket(sock, Sn_MR_UDP, port, 0) == sock;
}

void mbox_write(Mailbox *m, const void *src, uint32_t n)
{
    m->seq = m->seq + 1;   /* odd: writing */
    __dmb();
    memcpy(m->data, src, n);
    __dmb();
    m->seq = m->seq + 1;   /* even: done */
}

uint32_t mbox_read(Mailbox *m, void *dst, uint32_t n)
{
    uint32_t s1, s2;
    do {
        s1 = m->seq;
        __dmb();
        memcpy(dst, m->data, n);
        __dmb();
        s2 = m->seq;
    } while (s1 != s2 || (s1 & 1u));
    return s1;
}
