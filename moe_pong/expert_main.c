/* expert_main.c -- firmware for the two expert boards (no VGA).
 *
 * Built twice: expert_e1 (MY_ID 4, MY_EXPERT 1) and expert_e2 (MY_ID 5, MY_EXPERT 2).
 * Loop: wait for a 136-byte request on port 5002, run moe_expert(MY_EXPERT),
 * send the 132-byte reply back to whoever asked. One USB-serial STAT line
 * per second. The LED blinks while requests are coming in.
 *
 * Single core, plain polling loop: there is nothing else for the board to do.
 */
#include <stdio.h>
#include <string.h>

#include "pico/stdlib.h"

#include "port_common.h"
#include "wizchip_conf.h"
#include "socket.h"

#include "moe.h"
#include "netlink.h"
#include "protocol.h"

#ifndef MY_ID
#error "Define MY_ID (4 or 5)"
#endif
#ifndef MY_EXPERT
#error "Define MY_EXPERT (1 or 2)"
#endif

_Static_assert(EXPERT_H == MOE_H, "protocol EXPERT_H must match the model's MOE_H");

#ifndef PICO_DEFAULT_LED_PIN
#define PICO_DEFAULT_LED_PIN 25
#endif
#define LED_PIN PICO_DEFAULT_LED_PIN

int main(void)
{
    set_sys_clock_khz(150000, true);
    stdio_init_all();

    gpio_init(LED_PIN);
    gpio_set_dir(LED_PIN, GPIO_OUT);
    gpio_put(LED_PIN, 1);

    sleep_ms(2000);   /* give USB serial a moment so the boot lines are seen */
    printf("BOOT expert E%d board .%d\n", MY_EXPERT, MY_ID);

    net_init(MY_ID);
    if (!net_open_udp(0, PORT_EXPERT)) {
        printf("ERROR socket() failed\n");
        while (1) tight_loop_contents();
    }
    gpio_put(LED_PIN, 0);

    static uint8_t buf[256];
    static ExpertReq req;
    static ExpertRep rep;
    uint8_t  from_ip[4];
    uint16_t from_port;

    uint32_t n_req = 0, n_bad = 0, n_senderr = 0;
    uint32_t us_sum = 0, us_max = 0, n_sec = 0;
    uint32_t total_req = 0;
    uint64_t next_print = time_us_64() + 1000000;
    uint64_t led_off_at = 0;

    while (1) {
        if (getSn_RX_RSR(0) > 0) {
            int32_t len = recvfrom(0, buf, sizeof(buf), from_ip, &from_port);
            if (len != (int32_t)sizeof(ExpertReq)) {
                n_bad++;
            } else {
                /* The packet structs are packed (alignment 1). The FPU can't load
                 * unaligned floats, so the model works on aligned copies. */
                float h[MOE_H], out[MOE_H];
                memcpy(&req, buf, sizeof(req));
                memcpy(h, req.h, sizeof(h));
                uint32_t t0 = time_us_32();
                moe_expert(MY_EXPERT, h, req.paddle, out);
                uint32_t dt = time_us_32() - t0;
                rep.seq = req.seq;
                memcpy(rep.out, out, sizeof(out));
                if (sendto(0, (uint8_t *)&rep, sizeof(rep), from_ip, from_port)
                        != (int32_t)sizeof(rep))
                    n_senderr++;
                n_req++;
                total_req++;
                us_sum += dt;
                if (dt > us_max) us_max = dt;
                gpio_put(LED_PIN, 1);
                led_off_at = time_us_64() + 50000;
            }
        }

        uint64_t now = time_us_64();
        if (led_off_at && now > led_off_at) {
            gpio_put(LED_PIN, 0);
            led_off_at = 0;
        }
        if (now >= next_print) {
            n_sec++;
            printf("STAT role=E%d t=%lu req_s=%lu total=%lu bad=%lu senderr=%lu us_avg=%lu us_max=%lu\n",
                   MY_EXPERT, (unsigned long)n_sec, (unsigned long)n_req,
                   (unsigned long)total_req, (unsigned long)n_bad, (unsigned long)n_senderr,
                   (unsigned long)(n_req ? us_sum / n_req : 0), (unsigned long)us_max);
            n_req = 0;
            us_sum = 0;
            us_max = 0;
            next_print += 1000000;
        }
    }
}
