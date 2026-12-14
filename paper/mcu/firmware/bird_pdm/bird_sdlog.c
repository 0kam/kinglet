/* Written with Claude (Anthropic) under the author's direction; see paper/README.md. */
/* microSD logging of every window (format: bird_sdlog.h). FatFs over SPI as in the SDK's pdm_record
 * scenario app (pins and chip-select callbacks from its spi_fatfs.c; MIT licence, Himax).
 *
 * Runs in the main loop after each inference; the PDM DMA keeps filling its ring meanwhile (the
 * SDK's SPI driver moves bytes by interrupt, not DMA). A write longer than the ring's slack drops
 * the next window through bird_pdm.c's existing overrun check; it never corrupts a stored one.
 * Every FatFs result is checked; the first failure stops logging until reset, without touching the
 * card again (no close: every window already written was synced, and more I/O on a failing card
 * would only add timeouts). */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "WE2_device.h"
#include "WE2_core.h"
#include "xprintf.h"
#include "ff.h"
#include "hx_drv_gpio.h"
#include "hx_drv_scu.h"

#include "bird_link.h"
#include "bird_sdlog.h"
#include "common_config.h"
#include "cvapp_bird.h"
#include "mel_assets.h"

#ifndef BIRD_SD_AUDIO
#define BIRD_SD_AUDIO 0
#endif

#define CPU_CLK (0xffffff + 1)

/* Chip-select callbacks the SDK's mmc_spi port calls (copied from pdm_record/spi_fatfs.c). */
void SSPI_CS_GPIO_Output_Level(bool setLevelHigh)
{
    hx_drv_gpio_set_out_value(GPIO16, (GPIO_OUT_LEVEL_E)setLevelHigh);
}

void SSPI_CS_GPIO_Pinmux(bool setGpioFn)
{
    if (setGpioFn)
        hx_drv_scu_set_PB5_pinmux(SCU_PB5_PINMUX_GPIO16, 0);
    else
        hx_drv_scu_set_PB5_pinmux(SCU_PB5_PINMUX_SPI_M_CS_1, 0);
}

void SSPI_CS_GPIO_Dir(bool setDirOut)
{
    if (setDirOut)
        hx_drv_gpio_set_output(GPIO16, GPIO_OUT_HIGH);
    else
        hx_drv_gpio_set_input(GPIO16);
}

/* Standard 44-byte PCM WAV header (all fields naturally aligned, no padding). */
typedef struct {
    char riff[4];
    uint32_t riff_bytes;
    char wave[4], fmt[4];
    uint32_t fmt_bytes;
    uint16_t format, channels;
    uint32_t rate, byte_rate;
    uint16_t block_align, bits;
    char data[4];
    uint32_t data_bytes;
} wav_header_t;
_Static_assert(sizeof(wav_header_t) == 44, "wav header");

static FATFS fs;
static FIL f_bin, f_csv;
#if BIRD_SD_AUDIO
static FIL f_wav;
static wav_header_t wav;
#endif
static bird_log_header_t hdr;
_Static_assert(sizeof(BIRD_MODEL_ID) <= sizeof(hdr.model), "model ID too long for the card header");
static bird_log_record_t rec;
static char line[160];
static char dir[8];
static bool active = false, files_open = false;
static uint32_t cpu_hz_, n_in_file = 0;

static bool close_one(FIL *f, const char *name)
{
    FRESULT r = f_close(f);
    if (r != FR_OK)
        xprintf("[sd] close %s failed (FRESULT %d)\n", name, (int)r);
    return r == FR_OK;
}

static void fail(const char *what, FRESULT r)
{
    xprintf("[sd] %s failed (FRESULT %d%s): logging off until reset, classification continues\n",
            what, (int)r, r == FR_DENIED ? ", card or directory full" : "");
    active = false;
    files_open = false; /* left open on purpose, see the top of this file */
}

/* FatFs reports a full volume as a short write with FR_OK; map it to FR_DENIED. */
static FRESULT write_all(FIL *f, const void *p, UINT n)
{
    UINT bw = 0;
    FRESULT r = f_write(f, p, n, &bw);
    return (r == FR_OK && bw != n) ? FR_DENIED : r;
}

/* Normal end of a chunk: final WAV header (sizes), then close every file. */
static bool close_chunk(void)
{
    files_open = false;
#if BIRD_SD_AUDIO
    wav.riff_bytes = 36 + wav.data_bytes;
    FRESULT r;
    if ((r = f_lseek(&f_wav, 0)) != FR_OK || (r = write_all(&f_wav, &wav, sizeof(wav))) != FR_OK) {
        xprintf("[sd] final WAV header failed (FRESULT %d)\n", (int)r);
        return false;
    }
    if (!close_one(&f_wav, "WAV"))
        return false;
#endif
    return close_one(&f_bin, "BIN") && close_one(&f_csv, "CSV");
}

static FRESULT open_new(FIL *f, char c, const char *ext)
{
    char path[24];
    xsprintf(path, "%s/%c%04u.%s", dir, c, (unsigned)hdr.chunk, ext);
    return f_open(f, path, FA_CREATE_NEW | FA_WRITE); /* never overwrites */
}

static bool open_chunk(void)
{
    FRESULT r;
    if ((r = open_new(&f_bin, 'F', "BIN")) != FR_OK) {
        fail("open BIN", r);
        return false;
    }
    if ((r = open_new(&f_csv, 'D', "CSV")) != FR_OK) {
        fail("open CSV", r); /* leaves an empty Fcccc.BIN; the reader skips it */
        return false;
    }
#if BIRD_SD_AUDIO
    if ((r = open_new(&f_wav, 'A', "WAV")) != FR_OK) {
        fail("open WAV", r);
        return false;
    }
#endif
    files_open = true;
    n_in_file = 0;
    if ((r = write_all(&f_bin, &hdr, sizeof(hdr))) != FR_OK) {
        fail("write BIN header", r);
        return false;
    }
    static const char csv_head[] = "window,first_xfer,class,code,prob,unix_ms\n";
    if ((r = write_all(&f_csv, csv_head, sizeof(csv_head) - 1)) != FR_OK) {
        fail("write CSV header", r);
        return false;
    }
#if BIRD_SD_AUDIO
    memcpy(wav.riff, "RIFF", 4);
    memcpy(wav.wave, "WAVE", 4);
    memcpy(wav.fmt, "fmt ", 4);
    memcpy(wav.data, "data", 4);
    wav.fmt_bytes = 16;
    wav.format = 1;
    wav.channels = 1;
    wav.rate = hdr.rate_hz;
    wav.byte_rate = hdr.rate_hz * 2;
    wav.block_align = 2;
    wav.bits = 16;
    wav.data_bytes = 0; /* sizes written when the chunk closes; after a power cut the host takes
                           them from the file length (kinglet.boardlog.read_wav) */
    wav.riff_bytes = 36;
    if ((r = write_all(&f_wav, &wav, sizeof(wav))) != FR_OK) {
        fail("write WAV header", r);
        return false;
    }
#endif
    xprintf("[sd] new chunk %s/F%04u.BIN\n", dir, (unsigned)hdr.chunk);
    return true;
}

/* Optional START.TXT at the card root: its first line (e.g. "2026-12-05T06:00:00+09:00", the time
 * capture starts) is copied into this session's headers unparsed; the host interprets it. The file
 * is then renamed START.OLD, so a session after an unintended reboot gets no (stale) start time. */
static void read_start_time(void)
{
    FIL f;
    UINT br = 0;
    FRESULT r = f_open(&f, "START.TXT", FA_READ);
    if (r == FR_NO_FILE)
        return;
    if (r != FR_OK) {
        xprintf("[sd] START.TXT not read (FRESULT %d)\n", (int)r);
        return;
    }
    r = f_read(&f, hdr.start_time, sizeof(hdr.start_time) - 1, &br);
    if (r != FR_OK) {
        xprintf("[sd] START.TXT not read (FRESULT %d)\n", (int)r);
        br = 0;
    }
    if ((r = f_close(&f)) != FR_OK)
        xprintf("[sd] close START.TXT failed (FRESULT %d)\n", (int)r);
    r = f_unlink("START.OLD");
    if (r == FR_OK || r == FR_NO_FILE)
        r = f_rename("START.TXT", "START.OLD");
    if (r != FR_OK)
        xprintf("[sd] START.TXT not renamed (FRESULT %d): a later boot will reuse it\n", (int)r);
    hdr.start_time[br] = 0;
    for (UINT i = 0; i < br; i++)
        if (hdr.start_time[i] == '\r' || hdr.start_time[i] == '\n') {
            hdr.start_time[i] = 0;
            break;
        }
    /* zero the tail so the header bytes do not depend on what followed the first line */
    const size_t len = strlen(hdr.start_time);
    memset(hdr.start_time + len, 0, sizeof(hdr.start_time) - len);
}

void bird_sdlog_init(uint32_t cpu_hz, uint32_t rate_hz, uint32_t xfer_samples,
                     uint32_t window_samples, int golden_pass)
{
    cpu_hz_ = cpu_hz;
    const int8_t *e;
    float scale;
    int zp;
    if (cv_bird_emb(&e, &scale, &zp) != BIRD_LOG_FEATURE_LEN) {
        xprintf("[sd] model has no %d-byte int8 feature: logging off\n", BIRD_LOG_FEATURE_LEN);
        return;
    }

    hx_drv_scu_set_PB2_pinmux(SCU_PB2_PINMUX_SPI_M_DO_1, 1);
    hx_drv_scu_set_PB3_pinmux(SCU_PB3_PINMUX_SPI_M_DI_1, 1);
    hx_drv_scu_set_PB4_pinmux(SCU_PB4_PINMUX_SPI_M_SCLK_1, 1);
    hx_drv_scu_set_PB5_pinmux(SCU_PB5_PINMUX_SPI_M_CS_1, 1);

    FRESULT r = f_mount(&fs, "", 1);
    if (r != FR_OK) {
        xprintf("[sd] no card or no FAT or exFAT file system (f_mount FRESULT %d): logging off, "
                "classification continues\n", (int)r);
        return;
    }

    memset(&hdr, 0, sizeof(hdr));
    read_start_time();

    /* session = first unused KLnnnn (bounded scan, as pdm_record's RecordAudioNNNN) */
    FILINFO fno;
    uint32_t s = 0;
    for (; s < 10000; s++) {
        xsprintf(dir, "KL%04u", (unsigned)s);
        r = f_stat(dir, &fno);
        if (r == FR_NO_FILE)
            break;
        if (r != FR_OK) {
            xprintf("[sd] stat %s failed (FRESULT %d): logging off\n", dir, (int)r);
            return;
        }
    }
    if (s == 10000) {
        xprintf("[sd] KL0000-KL9999 all exist: logging off\n");
        return;
    }
    if ((r = f_mkdir(dir)) != FR_OK) {
        xprintf("[sd] mkdir %s failed (FRESULT %d%s): logging off\n", dir, (int)r,
                r == FR_DENIED ? ", card full" : "");
        return;
    }

    memcpy(hdr.magic, "KLGH", 4);
    hdr.version = BIRD_LOG_VERSION;
    hdr.header_bytes = sizeof(bird_log_header_t);
    hdr.record_bytes = sizeof(bird_log_record_t);
    hdr.feature_len = BIRD_LOG_FEATURE_LEN;
    hdr.session = s;
    hdr.chunk = 0;
    hdr.feature_scale = scale;
    hdr.feature_zero_point = zp;
    hdr.rate_hz = rate_hz;
    hdr.window_samples = window_samples;
    hdr.xfer_samples = xfer_samples;
    hdr.golden_pass = golden_pass ? 1 : 0;
    strncpy(hdr.model, BIRD_MODEL_ID, sizeof(hdr.model) - 1);
    memcpy(rec.magic, "KLGR", 4);

    active = true;
    xprintf("[sd] logging every window to %s/ (start time \"%s\"%s)\n", dir, hdr.start_time,
            BIRD_SD_AUDIO ? ", with raw audio" : "");
}

int bird_sdlog_session(void)
{
    return active ? (int)hdr.session : -1;
}

void bird_sdlog_window(uint32_t window, uint32_t first_xfer, uint64_t unix_ms, const int16_t *audio)
{
    if (!active)
        return;
    uint32_t t1, l1, t2, l2;
    SystemGetTick(&t1, &l1);
    if (!files_open && !open_chunk())
        return;

    const int8_t *e;
    float scale;
    int zp;
    cv_bird_emb(&e, &scale, &zp); /* length checked in bird_sdlog_init */
    rec.window = window;
    rec.unix_ms = unix_ms;
    rec.first_xfer = first_xfer;
    memcpy(rec.feature, e, BIRD_LOG_FEATURE_LEN);
    rec.crc32 = bird_crc32(&rec, offsetof(bird_log_record_t, crc32));
    FRESULT r;
    if ((r = write_all(&f_bin, &rec, sizeof(rec))) != FR_OK) {
        fail("write BIN", r);
        return;
    }

    const float *probs = cv_bird_probs();
    char ms[16];
    bird_link_fmt_ms(ms, unix_ms);
    for (int c = 0; c < BIRD_N_CLASSES - 1; c++) { /* last class is "other", not a detection */
        if (probs[c] < BIRD_LOG_CSV_MIN_PROB)
            continue;
        const int milli = (int)(probs[c] * 1000.0f + 0.5f); /* xprintf has no %f */
        const int n = snprintf(line, sizeof(line), "%u,%u,%d,%s,%d.%03d,%s\n", (unsigned)window,
                               (unsigned)first_xfer, c, bird_codes[c], milli / 1000, milli % 1000, ms);
        if (n < 0 || (size_t)n >= sizeof(line)) {
            fail("format CSV", FR_INVALID_PARAMETER);
            return;
        }
        if ((r = write_all(&f_csv, line, n)) != FR_OK) {
            fail("write CSV", r);
            return;
        }
    }

#if BIRD_SD_AUDIO
    if ((r = write_all(&f_wav, audio, hdr.window_samples * sizeof(int16_t))) != FR_OK) {
        fail("write WAV", r);
        return;
    }
    wav.data_bytes += hdr.window_samples * sizeof(int16_t);
    if ((r = f_sync(&f_wav)) != FR_OK) {
        fail("sync WAV", r);
        return;
    }
#else
    (void)audio;
#endif
    /* sync every window: a power cut loses at most the window being written */
    if ((r = f_sync(&f_bin)) != FR_OK) {
        fail("sync BIN", r);
        return;
    }
    if ((r = f_sync(&f_csv)) != FR_OK) {
        fail("sync CSV", r);
        return;
    }
    if (++n_in_file == BIRD_LOG_WINDOWS_PER_FILE) {
        if (!close_chunk()) {
            fail("close chunk", FR_DISK_ERR); /* the failing call was printed above */
            return;
        }
        hdr.chunk++;
    }
    SystemGetTick(&t2, &l2);
    const uint32_t cyc = (l2 - l1) * CPU_CLK + (t1 - t2);
    xprintf("[sd %u] %u ms\n", (unsigned)window, (unsigned)(cyc / (cpu_hz_ / 1000)));
}
