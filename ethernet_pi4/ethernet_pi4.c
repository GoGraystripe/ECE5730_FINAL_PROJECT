/**
 * Serial chat between two Picos over Ethernet (WIZnet Ethernet HAT, W5100S).
 *
 * Type a line in this Pico's serial monitor and press Enter: it is sent as one
 * UDP packet to the other Pico, which prints it in its own serial monitor.
 * Both directions work at the same time.
 *
 * The other board runs ethernet_pi3 (same code, addresses swapped).
 *
 *   this board  : pi4  192.168.11.4
 *   other board : pi3  192.168.11.3
 *
 * Serial monitor: 115200 baud, line ending LF or CRLF.
 */

#include <stdio.h>
#include <string.h>

#include "pico/stdlib.h"

#include "port_common.h"
#include "wizchip_conf.h"
#include "wizchip_spi.h"
#include "socket.h"

/* ---- The only lines that differ between ethernet_pi3 and ethernet_pi4 ---- */
#define MY_NAME "pi4"
#define PEER_NAME "pi3"
#define MY_LAST_OCTET 4
#define PEER_LAST_OCTET 3
/* -------------------------------------------------------------------------- */

#define SOCKET_UDP 0      /* W5100S has sockets 0-3 */
#define UDP_PORT 5000     /* both boards send to and listen on this port */
#define LINE_MAX 128      /* longest line you can type / receive */

static wiz_NetInfo g_net_info = {
    .mac = {0x00, 0x08, 0xDC, 0x12, 0x34, MY_LAST_OCTET}, /* must differ between boards */
    .ip = {192, 168, 11, MY_LAST_OCTET},
    .sn = {255, 255, 255, 0},
    .gw = {192, 168, 11, 1},
    .dns = {8, 8, 8, 8},
    .dhcp = NETINFO_STATIC,
};

static uint8_t g_peer_ip[4] = {192, 168, 11, PEER_LAST_OCTET};

static char g_line[LINE_MAX + 1]; /* characters typed so far */
static int g_line_len = 0;

static uint8_t g_rx_buf[LINE_MAX + 1];

/* Send the typed line to the other board as one UDP packet. */
static void send_line(void) {
    g_line[g_line_len] = '\0';
    int32_t ret = sendto(SOCKET_UDP, (uint8_t *)g_line, g_line_len, g_peer_ip, UDP_PORT);
    if (ret < 0) {
        printf("[send failed (%ld): is %s connected?]\n", (long)ret, PEER_NAME);
    } else {
        printf("%s (me): %s\n", MY_NAME, g_line);
    }
    g_line_len = 0;
}

/* Collect typed characters without waiting; send when Enter is pressed. */
static void poll_keyboard(void) {
    int c;
    while ((c = getchar_timeout_us(0)) != PICO_ERROR_TIMEOUT) {
        if (c == '\r' || c == '\n') {
            if (g_line_len > 0) { /* skips the '\n' after a '\r' (CRLF) and blank lines */
                send_line();
            }
        } else if (c == '\b' || c == 0x7F) { /* backspace / delete */
            if (g_line_len > 0) {
                g_line_len--;
            }
        } else if (g_line_len < LINE_MAX) {
            g_line[g_line_len++] = (char)c;
        } /* characters past LINE_MAX are dropped */
    }
}

/* Print every packet that has arrived from the other board. */
static void poll_network(void) {
    uint8_t from_ip[4];
    uint16_t from_port;

    while (getSn_RX_RSR(SOCKET_UDP) > 0) {
        int32_t len = recvfrom(SOCKET_UDP, g_rx_buf, LINE_MAX, from_ip, &from_port);
        if (len <= 0) {
            break;
        }
        g_rx_buf[len] = '\0';
        printf("%s: %s\n", PEER_NAME, (char *)g_rx_buf);
    }
}

int main() {
    stdio_init_all();
    sleep_ms(3000); /* time to open the serial monitor */
    printf("\n=== Ethernet chat: %s ===\n", MY_NAME);

    wizchip_spi_initialize();
    wizchip_cris_initialize();
    wizchip_reset();
    printf("Waiting for Ethernet link...\n");
    wizchip_initialize(); /* waits here until the cable has a link */
    wizchip_check();      /* stops here with ACCESS ERR if the W5100S does not answer */
    network_initialize(g_net_info);
    print_network_information(g_net_info);

    if (socket(SOCKET_UDP, Sn_MR_UDP, UDP_PORT, 0) != SOCKET_UDP) {
        printf("socket() failed\n");
        while (true) {
            tight_loop_contents();
        }
    }
    printf("Ready. Type a message and press Enter to send it to %s.\n", PEER_NAME);

    while (true) {
        poll_keyboard();
        poll_network();
    }
}
