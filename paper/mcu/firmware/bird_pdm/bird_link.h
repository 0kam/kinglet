/* Written with Claude (Anthropic) under the author's direction; see paper/README.md. */
/* Link to a XIAO nRF52840 plugged into the board's socket (paper/mcu/xiao): the XIAO keeps the
 * wall-clock time and passes the results on over Bluetooth. UART1, 115200 8N1, text lines:
 *   board -> "?\n"                               XIAO answers "T<unix ms>\n" ("T0\n": clock not set)
 *   board -> "W,<window>,<unix ms>,<code>:<milli-prob>,...\n"   the five highest classes of a window
 *   board -> "S,<session or -1>,<audio 0|1>\n"   card state after the window: the KLnnnn being
 *                                                written (-1: logging off), and whether audio is stored
 * Without a XIAO nothing answers: the time is 0 and the result lines go nowhere. */
#ifndef BIRD_LINK_H_
#define BIRD_LINK_H_

#include <stdint.h>

#include "cvapp_bird.h"

#ifdef __cplusplus
extern "C" {
#endif

void bird_link_init(void);
/* Ask the XIAO for the time; 0 if it does not answer within BIRD_LINK_TIMEOUT_MS, if its clock is
 * not set, or before bird_link_init. */
uint64_t bird_link_time_ms(uint32_t cpu_hz);
void bird_link_result(uint32_t window, uint64_t unix_ms, const bird_result_t *r);
void bird_link_card(int session, int audio);
/* Unix ms as decimal text ("0" for no time); xprintf and newlib-nano have no 64-bit format. */
void bird_link_fmt_ms(char out[16], uint64_t unix_ms);

#ifdef __cplusplus
}
#endif

#endif /* BIRD_LINK_H_ */
