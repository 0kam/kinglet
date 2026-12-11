/* Written with Claude (Anthropic) under the author's direction; see paper/README.md. */
/* microSD log of every window: the record layout (the one definition; kinglet/boardlog.py mirrors
 * it and tests/test_boardlog.py checks the two agree, so change both together and bump
 * BIRD_LOG_VERSION).
 *
 * Card layout: one directory per boot (session) KLnnnn/, holding chunks of
 * BIRD_LOG_WINDOWS_PER_FILE windows:
 *   Fcccc.BIN  bird_log_header_t, then one bird_log_record_t per window (every window)
 *   Dcccc.CSV  window,first_xfer,class,code,prob,unix_ms for each class with prob >= BIRD_LOG_CSV_MIN_PROB
 *   Acccc.WAV  only with BIRD_SD_AUDIO=1: the 16-bit audio of the same windows, in the same order
 * All integers little-endian (the board's byte order); structs are written as they lie in memory
 * (every field naturally aligned, no padding, checked by the asserts below). */
#ifndef BIRD_SDLOG_H_
#define BIRD_SDLOG_H_

#include <stdint.h>

/* 2: unix_ms in every record and CSV row */
#define BIRD_LOG_VERSION 2
#define BIRD_LOG_FEATURE_LEN 1280
#define BIRD_LOG_WINDOWS_PER_FILE 720 /* 720 x 5.12 s = 61.4 min per chunk */
/* Detections listed in the CSV (the binary file holds every window regardless). 0.1 is the
 * window-detection threshold of the paper's parity test (BUILD.md section 2). */
#define BIRD_LOG_CSV_MIN_PROB 0.1f

typedef struct {
    char magic[4];               /* "KLGH" */
    uint16_t version;            /* BIRD_LOG_VERSION */
    uint16_t header_bytes;       /* sizeof(bird_log_header_t) */
    uint16_t record_bytes;       /* sizeof(bird_log_record_t) */
    uint16_t feature_len;        /* BIRD_LOG_FEATURE_LEN */
    uint32_t session;            /* nnnn of the KLnnnn directory */
    uint32_t chunk;              /* cccc of the file name */
    float feature_scale;         /* float feature = (q - zero_point) * scale */
    int32_t feature_zero_point;
    uint32_t rate_hz;            /* PDM sample rate measured at boot */
    uint32_t window_samples;     /* 160000 */
    uint32_t xfer_samples;       /* samples per DMA transfer (6400) */
    uint32_t golden_pass;        /* 1 if the boot-time golden check passed */
    char model[40];              /* model identifier (BIRD_MODEL_ID), NUL-padded */
    char start_time[44];         /* first line of START.TXT on the card, verbatim; empty if none */
} bird_log_header_t;

typedef struct {
    char magic[4];               /* "KLGR" */
    uint32_t window;             /* window number, as "[win N]" on the UART */
    uint64_t unix_ms;            /* wall-clock time (Unix, ms) read from the XIAO when the window's last
                                    transfer was taken from the ring, i.e. at the window's end; 0 if no
                                    XIAO answered or its clock is not set (bird_link.h) */
    uint32_t first_xfer;         /* DMA transfer index of the window's first sample: the window
                                    starts first_xfer * xfer_samples / rate_hz s after capture start */
    int8_t feature[BIRD_LOG_FEATURE_LEN]; /* int8 trunk feature */
    uint32_t crc32;              /* CRC-32 (zlib) of the bytes before this field */
} bird_log_record_t;

_Static_assert(sizeof(bird_log_header_t) == 128, "header layout");
_Static_assert(sizeof(bird_log_record_t) == 1304, "record layout");

/* CRC-32 as zlib.crc32 (reflected polynomial 0xEDB88320). Bitwise: about 1,300 x 8 steps per
 * record, negligible next to the 5.12-s window. Inline so the host test can compile it. */
static inline uint32_t bird_crc32(const void *data, uint32_t n)
{
    const uint8_t *p = (const uint8_t *)data;
    uint32_t c = 0xFFFFFFFFu;
    while (n--) {
        c ^= *p++;
        for (int k = 0; k < 8; k++)
            c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
    return ~c;
}

#ifdef __cplusplus
extern "C" {
#endif

/* Mount the card and create the session directory. Without a card (or on any error) logging is
 * off and bird_sdlog_window does nothing; classification and the UART output go on as before. */
void bird_sdlog_init(uint32_t cpu_hz, uint32_t rate_hz, uint32_t xfer_samples,
                     uint32_t window_samples, int golden_pass);
/* Append the window just classified (feature, detections, and with BIRD_SD_AUDIO its audio).
 * On the first card error logging stops for the rest of the session (printed on the UART). */
void bird_sdlog_window(uint32_t window, uint32_t first_xfer, uint64_t unix_ms, const int16_t *audio);
/* The session number nnnn of KLnnnn while logging is on, -1 while it is off. */
int bird_sdlog_session(void);

#ifdef __cplusplus
}
#endif

#endif /* BIRD_SDLOG_H_ */
