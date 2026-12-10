/* Written with Claude (Anthropic) under the author's direction; see paper/README.md. */
/* XIAO nRF52840 plugged into the Grove Vision AI V2: a clock and a pipe.
 *
 * The Grove board has no clock and no radio. This firmware keeps wall-clock time (set from a
 * phone or computer over Bluetooth, lost at power-off) and passes the board's results on.
 *
 * UART to the board (D6 TX, D7 RX, 115200 8N1), text lines ending in "\n":
 *   board -> "?"          answered with "T<unix ms>" ("T0" while the clock is not set)
 *   board -> anything else  sent on unchanged as Bluetooth notifications
 * Bluetooth: the Nordic UART Service UUIDs, device name "Kinglet".
 *   notify characteristic  the board's lines, cut into pieces of at most 20 bytes
 *   write characteristic   "T<unix ms>" sets the clock
 * Anyone in radio range can connect: there is no pairing. */

#include <stdlib.h>
#include <string.h>

#include <zephyr/bluetooth/bluetooth.h>
#include <zephyr/bluetooth/conn.h>
#include <zephyr/bluetooth/gatt.h>
#include <zephyr/bluetooth/uuid.h>
#include <zephyr/device.h>
#include <zephyr/drivers/uart.h>
#include <zephyr/kernel.h>
#include <zephyr/sys/printk.h>

#define LINE_MAX 160
#define UNIX_MS_MIN 1600000000000LL /* 2020-09: anything earlier is not a real time */

static const struct device *const uart = DEVICE_DT_GET(DT_NODELABEL(uart0));
K_MSGQ_DEFINE(lines, LINE_MAX, 8, 1);

/* Unix time in ms at uptime 0; 0 while the clock is not set. The uptime counter runs from the
 * 32.768 kHz crystal. */
static int64_t clock_offset_ms;

static void uart_isr(const struct device *dev, void *user)
{
	static char line[LINE_MAX];
	static size_t n;
	uint8_t c;

	ARG_UNUSED(user);
	if (!uart_irq_update(dev) || !uart_irq_rx_ready(dev)) {
		return;
	}
	while (uart_fifo_read(dev, &c, 1) == 1) {
		if (c != '\n') {
			if (n < LINE_MAX - 2) {
				line[n++] = c;
			}
			continue;
		}
		if (n == 1 && line[0] == '?') { /* the time is taken here, in the interrupt */
			const int64_t off = clock_offset_ms;

			n = snprintk(line, LINE_MAX - 1, "T%lld", off ? off + k_uptime_get() : 0LL);
		}
		line[n] = '\n';
		line[n + 1] = 0;
		(void)k_msgq_put(&lines, line, K_NO_WAIT); /* full queue: the line is dropped */
		n = 0;
	}
}

#define NUS_UUID(n) BT_UUID_128_ENCODE(0x6e400000 + (n), 0xb5a3, 0xf393, 0xe0a9, 0xe50e24dcca9e)
static const struct bt_uuid_128 nus_uuid = BT_UUID_INIT_128(NUS_UUID(1));
static const struct bt_uuid_128 write_uuid = BT_UUID_INIT_128(NUS_UUID(2));
static const struct bt_uuid_128 notify_uuid = BT_UUID_INIT_128(NUS_UUID(3));

static ssize_t on_write(struct bt_conn *conn, const struct bt_gatt_attr *attr, const void *buf,
			uint16_t len, uint16_t offset, uint8_t flags)
{
	char text[24] = {0};

	ARG_UNUSED(conn);
	ARG_UNUSED(attr);
	ARG_UNUSED(offset);
	ARG_UNUSED(flags);
	memcpy(text, buf, MIN(len, sizeof(text) - 1));
	const int64_t now = text[0] == 'T' ? strtoll(text + 1, NULL, 10) : 0;

	if (now >= UNIX_MS_MIN) {
		const int64_t off = now - k_uptime_get();
		const unsigned int key = irq_lock(); /* the UART interrupt reads it */

		clock_offset_ms = off;
		irq_unlock(key);
	}
	return len;
}

BT_GATT_SERVICE_DEFINE(nus, BT_GATT_PRIMARY_SERVICE(&nus_uuid),
		       BT_GATT_CHARACTERISTIC(&notify_uuid.uuid, BT_GATT_CHRC_NOTIFY,
					      BT_GATT_PERM_NONE, NULL, NULL, NULL),
		       BT_GATT_CCC(NULL, BT_GATT_PERM_READ | BT_GATT_PERM_WRITE),
		       BT_GATT_CHARACTERISTIC(&write_uuid.uuid,
					      BT_GATT_CHRC_WRITE | BT_GATT_CHRC_WRITE_WITHOUT_RESP,
					      BT_GATT_PERM_WRITE, NULL, on_write, NULL));
#define NOTIFY_ATTR (&nus.attrs[2])

static const struct bt_data ad[] = {
	BT_DATA_BYTES(BT_DATA_FLAGS, BT_LE_AD_GENERAL | BT_LE_AD_NO_BREDR),
	BT_DATA(BT_DATA_NAME_COMPLETE, CONFIG_BT_DEVICE_NAME, sizeof(CONFIG_BT_DEVICE_NAME) - 1),
};
static const struct bt_data sd[] = {
	BT_DATA_BYTES(BT_DATA_UUID128_ALL, NUS_UUID(1)),
};

static void advertise(struct k_work *work)
{
	ARG_UNUSED(work);
	(void)bt_le_adv_start(BT_LE_ADV_CONN_FAST_2, ad, ARRAY_SIZE(ad), sd, ARRAY_SIZE(sd));
}
static K_WORK_DEFINE(advertise_work, advertise);

/* A connection object is free again: advertise for the next visitor. */
static void on_recycled(void)
{
	k_work_submit(&advertise_work);
}
BT_CONN_CB_DEFINE(conn_cb) = {.recycled = on_recycled};

int main(void)
{
	char line[LINE_MAX];

	if (!device_is_ready(uart) || bt_enable(NULL)) {
		return 0;
	}
	k_work_submit(&advertise_work);
	uart_irq_callback_set(uart, uart_isr);
	uart_irq_rx_enable(uart);

	for (;;) {
		k_msgq_get(&lines, line, K_FOREVER);
		const size_t len = strlen(line);

		if (line[0] == 'T') { /* answer to "?" */
			for (size_t i = 0; i < len; i++) {
				uart_poll_out(uart, line[i]);
			}
			continue;
		}
		/* 20 bytes fit the smallest Bluetooth packet; no subscriber: nothing is sent */
		for (size_t i = 0; i < len; i += 20) {
			(void)bt_gatt_notify(NULL, NOTIFY_ATTR, line + i, MIN(len - i, 20));
		}
	}
	return 0;
}
