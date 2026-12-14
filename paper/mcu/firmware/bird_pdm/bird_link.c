/* Written with Claude (Anthropic) under the author's direction; see paper/README.md. */
/* Link to the XIAO in the board's socket - see bird_link.h. */

#include <stdio.h>

#include "WE2_core.h"
#include "hx_drv_scu.h"
#include "hx_drv_uart.h"

#include "bird_link.h"
#include "mel_assets.h"

/* The answer is at most 15 bytes (1.3 ms at 115200 baud) and the XIAO sends it at once. */
#define BIRD_LINK_TIMEOUT_MS 10
#define CPU_CLK (0xffffff + 1) /* SysTick reload, as in bird_pdm.c */

static DEV_UART *link_uart;

/* One received byte if there is one; never waits. */
static int link_getc(char *c)
{
    int32_t avail = 0;
    link_uart->uart_control(UART_CMD_GET_RXAVAIL, (UART_CTRL_PARAM)&avail);
    return avail > 0 && link_uart->uart_read_nonblock(c, 1) > 0;
}

void bird_link_init(void)
{
    /* XIAO socket: D6 (XIAO TX) -> PB6 = UART1 RX, D7 (XIAO RX) <- PB7 = UART1 TX */
    hx_drv_scu_set_PB6_pinmux(SCU_PB6_PINMUX_UART1_RX, 1);
    hx_drv_scu_set_PB7_pinmux(SCU_PB7_PINMUX_UART1_TX, 1);
    link_uart = hx_drv_uart_get_dev(USE_DW_UART_1);
    if (link_uart)
        link_uart->uart_open(UART_BAUDRATE_115200);
}

uint64_t bird_link_time_ms(uint32_t cpu_hz)
{
    if (!link_uart)
        return 0;
    char c;
    while (link_getc(&c)) {} /* drop anything left over */
    link_uart->uart_write("?\n", 2);

    uint32_t t0, l0, t, l;
    SystemGetTick(&t0, &l0);
    uint64_t ms = 0;
    int digits = -1; /* -1: waiting for the 'T' */
    for (;;) {
        if (link_getc(&c)) {
            if (digits < 0 && c == 'T')
                digits = 0;
            else if (digits >= 0 && digits < 15 && c >= '0' && c <= '9')
                ms = ms * 10 + (uint64_t)(c - '0'), digits++;
            else
                return (c == '\n' && digits > 0) ? ms : 0; /* anything else is not an answer */
            continue;
        }
        SystemGetTick(&t, &l);
        if ((int64_t)(l - l0) * CPU_CLK + (int64_t)t0 - (int64_t)t >
            (int64_t)(cpu_hz / 1000) * BIRD_LINK_TIMEOUT_MS)
            return 0;
    }
}

void bird_link_fmt_ms(char out[16], uint64_t unix_ms)
{
    if (unix_ms)
        snprintf(out, 16, "%u%03u", (unsigned)(unix_ms / 1000), (unsigned)(unix_ms % 1000));
    else
        snprintf(out, 16, "0");
}

void bird_link_result(uint32_t window, uint64_t unix_ms, const bird_result_t *r)
{
    if (!link_uart)
        return;
    char line[160], ms[16]; /* same capacity as the XIAO's UART line buffer */
    bird_link_fmt_ms(ms, unix_ms);
    int n = snprintf(line, sizeof(line), "W,%u,%s", (unsigned)window, ms);
    for (int k = 0; k < 5; k++) {
        const size_t room = sizeof(line) - n - 1; /* keep a byte for the newline */
        const int len = snprintf(line + n, room, ",%s:%d", bird_codes[r->top_idx[k]],
                                 (int)(r->top_prob[k] * 1000.0f));
        if (len < 0 || (size_t)len >= room)
            return;
        n += len;
    }
    line[n++] = '\n';
    link_uart->uart_write(line, n);
}

void bird_link_card(int session, int audio)
{
    if (!link_uart)
        return;
    char line[24];
    int n = snprintf(line, sizeof(line), "S,%d,%d\n", session, audio ? 1 : 0);
    link_uart->uart_write(line, n);
}
