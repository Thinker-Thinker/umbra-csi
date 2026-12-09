// CENTRAL v2
//
//  * Broadcasts a SYNC every round (default 20 ms). SYNC carries the round
//    number and the whole timing/relay config, so changing a setting from the
//    PC never needs a reflash of the nodes.
//  * Receives CSI records and node-status messages from the nodes and hands
//    them to a queue. Nothing is printed from the Wi-Fi callback.
//  * A separate task writes CRC-framed binary to the PC (UART0, 921600 baud).
//  * Accepts text commands from the PC on the same serial port:
//        show
//        round <us>                  e.g. round 40000
//        slots <b_t0> <b_slot> <r_t0> <r_slot>
//        relay <node> <mask>         mask e.g. 0x06 (bit j = relay captures from node j)
//        relay all | relay default
//        rate <0..4>                 0=6M 1=12M 2=24M 3=36M 4=48M
//
// The baud rate is set in code (uart_set_baudrate), so no menuconfig/sdkconfig
// change is needed. The ROM boot text still prints at the default speed.

#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "esp_now.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_timer.h"
#include "esp_log.h"
#include "esp_system.h"
#include "nvs_flash.h"
#include "driver/uart.h"
#include "csi_proto.h"

#define PC_BAUD        921600
#define TX_QUEUE_LEN   100
#define STATUS_MS      1000

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------
static sync_pkt_t cfg;                       // template for every SYNC
static portMUX_TYPE cfg_mux = portMUX_INITIALIZER_UNLOCKED;
static volatile uint16_t round_ctr = 0;
static esp_timer_handle_t sync_timer;
static uint8_t g_reset_reason;

typedef struct { uint16_t len; uint8_t buf[256]; } fr_item_t;
static QueueHandle_t txq;

static volatile uint32_t rx_csi, rx_status, rx_bad, q_drop, tx_frames;
static volatile uint16_t sync_fail, sync_jitter_max, q_hwm;
static int64_t last_sync_t = 0;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
static void enqueue(const void *payload, size_t len)
{
    if (!txq || len > sizeof(((fr_item_t *)0)->buf)) return;   // txq: frames can arrive during init
    fr_item_t it;
    it.len = (uint16_t)len;
    memcpy(it.buf, payload, len);
    if (xQueueSend(txq, &it, 0) != pdTRUE) {
        q_drop++;
    } else {
        UBaseType_t n = uxQueueMessagesWaiting(txq);
        if (n > q_hwm) q_hwm = (uint16_t)n;
    }
}

static void say(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void say(const char *fmt, ...)
{
    uint8_t buf[200];
    buf[0] = FR_TEXT;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf((char *)buf + 1, sizeof(buf) - 1, fmt, ap);
    va_end(ap);
    if (n < 0) return;
    if (n > (int)sizeof(buf) - 2) n = sizeof(buf) - 2;
    enqueue(buf, (size_t)n + 1);
}

static void write_frame(const uint8_t *payload, size_t len)
{
    uint8_t buf[2 + 1 + 255 + 2];
    buf[0] = FR_MAGIC0;
    buf[1] = FR_MAGIC1;
    buf[2] = (uint8_t)len;
    memcpy(buf + 3, payload, len);
    uint16_t crc = csi_crc16(buf + 2, len + 1);
    buf[3 + len] = (uint8_t)(crc >> 8);
    buf[4 + len] = (uint8_t)(crc & 0xFF);
    uart_write_bytes(UART_NUM_0, (const char *)buf, len + 5);
    tx_frames++;
}

static bool cfg_ok(const sync_pkt_t *c)
{
    if (c->round_us < 5000 || c->round_us > 200000) return false;
    if (c->beacon_slot_us < 300 || c->report_slot_us < 1500) return false;
    if ((uint32_t)c->beacon_t0_us + 4u * c->beacon_slot_us + 300u > c->report_t0_us) return false;
    int nrec = 0;                       // one report slot per relayed record (+1 ms tail for status)
    for (int i = 0; i < NUM_NODES; i++) nrec += __builtin_popcount(c->relay_mask[i] & 0x0Fu & ~(1u << i));
    if ((uint32_t)c->report_t0_us + (uint32_t)nrec * c->report_slot_us + 1000u > c->round_us) return false;
    if (c->report_rate >= RATE_TABLE_LEN) return false;
    return true;
}

static void cfg_defaults(void)
{
    memset(&cfg, 0, sizeof(cfg));
    cfg.type = MSG_SYNC;
    cfg.proto = PROTO_VER;
    cfg.cfg_ver = 1;
    cfg.report_rate = DEF_REPORT_RATE;
    cfg.round_us = DEF_ROUND_US;
    cfg.beacon_t0_us = DEF_BEACON_T0_US;
    cfg.beacon_slot_us = DEF_BEACON_SLOT_US;
    cfg.report_t0_us = DEF_REPORT_T0_US;
    cfg.report_slot_us = DEF_REPORT_SLOT_US;
    cfg.relay_mask[0] = DEF_RELAY_N0;
    cfg.relay_mask[1] = DEF_RELAY_N1;
    cfg.relay_mask[2] = DEF_RELAY_N2;
    cfg.relay_mask[3] = DEF_RELAY_N3;
}

// ---------------------------------------------------------------------------
// SYNC timer (esp_timer task)
// ---------------------------------------------------------------------------
static void sync_timer_cb(void *arg)
{
    (void)arg;
    int64_t now = esp_timer_get_time();
    sync_pkt_t p;
    portENTER_CRITICAL(&cfg_mux);
    p = cfg;
    portEXIT_CRITICAL(&cfg_mux);

    if (last_sync_t) {
        int64_t dev = (now - last_sync_t) - (int64_t)p.round_us;
        if (dev < 0) dev = -dev;
        if (dev > sync_jitter_max) sync_jitter_max = (dev > 65535) ? 65535 : (uint16_t)dev;
    }
    last_sync_t = now;

    p.round = round_ctr++;
    if (esp_now_send(BROADCAST_MAC, (uint8_t *)&p, sizeof(p)) != ESP_OK) sync_fail++;
}

static void restart_sync_timer(void)
{
    esp_timer_stop(sync_timer);
    last_sync_t = 0;
    esp_timer_start_periodic(sync_timer, cfg.round_us);
}

// ---------------------------------------------------------------------------
// Receive from nodes (Wi-Fi task: copy and queue only)
// ---------------------------------------------------------------------------
static volatile int32_t rssi_sum[NUM_NODES];
static volatile uint32_t rssi_n[NUM_NODES];

static void recv_cb(const esp_now_recv_info_t *info, const uint8_t *data, int len)
{
    if (len < 1) { rx_bad++; return; }
    // Nodes' sensing beacons are broadcasts, so the central hears them too. Ignore silently.
    if (data[0] == MSG_BEACON && len == (int)sizeof(beacon_pkt_t)) return;
    // How well the central hears each node (nodes use MACs 1A:00:00:00:00:0<id>).
    if ((data[0] == MSG_CSI || data[0] == MSG_NODE_STATUS) && info && info->rx_ctrl && info->src_addr) {
        uint8_t id = info->src_addr[5];
        if (id < NUM_NODES && memcmp(info->src_addr, PEER_MACS[id], 6) == 0) {
            rssi_sum[id] += info->rx_ctrl->rssi;
            rssi_n[id]++;
        }
    }
    if (data[0] == MSG_CSI && len == (int)sizeof(csi_pkt_t)) {
        rx_csi++;
        enqueue(data, (size_t)len);
    } else if (data[0] == MSG_NODE_STATUS && len == (int)sizeof(node_status_t)) {
        rx_status++;
        enqueue(data, (size_t)len);
    } else {
        rx_bad++;
    }
}

// ---------------------------------------------------------------------------
// Serial output task
// ---------------------------------------------------------------------------
static void printer_task(void *arg)
{
    (void)arg;
    fr_item_t it;
    int64_t last_status = 0;
    while (1) {
        if (xQueueReceive(txq, &it, pdMS_TO_TICKS(100)) == pdTRUE) write_frame(it.buf, it.len);

        int64_t now_ms = esp_timer_get_time() / 1000;
        if (now_ms - last_status >= STATUS_MS) {
            last_status = now_ms;
            central_status_t s;
            memset(&s, 0, sizeof(s));
            s.type = FR_CENTRAL_STATUS;
            s.cfg_ver = cfg.cfg_ver;
            s.reset_reason = g_reset_reason;
            s.proto = PROTO_VER;
            s.uptime_ms = (uint32_t)now_ms;
            s.round = round_ctr;
            s.sync_fail = sync_fail;
            s.rx_csi = rx_csi;
            s.rx_status = rx_status;
            s.rx_bad = rx_bad;
            s.q_drop = q_drop;
            s.tx_frames = tx_frames;
            s.sync_jitter_max_us = sync_jitter_max;
            s.q_hwm = q_hwm;
            for (int i = 0; i < NUM_NODES; i++) {
                uint32_t n = rssi_n[i];
                int32_t sum = rssi_sum[i];
                rssi_n[i] = 0;
                rssi_sum[i] = 0;
                s.node_rssi[i] = n ? (int8_t)(sum / (int32_t)n) : 0;
            }
            sync_jitter_max = 0;
            q_hwm = 0;
            write_frame((const uint8_t *)&s, sizeof(s));
        }
    }
}

// ---------------------------------------------------------------------------
// Commands from the PC
// ---------------------------------------------------------------------------
static void show_cfg(void)
{
    say("cfg v%u round=%lu beacon=%u+%u report=%u+%u rate=%u relay=%02X,%02X,%02X,%02X",
        cfg.cfg_ver, (unsigned long)cfg.round_us, cfg.beacon_t0_us, cfg.beacon_slot_us,
        cfg.report_t0_us, cfg.report_slot_us, cfg.report_rate,
        cfg.relay_mask[0], cfg.relay_mask[1], cfg.relay_mask[2], cfg.relay_mask[3]);
}

static void commit(const sync_pkt_t *n, bool round_changed)
{
    if (!cfg_ok(n)) { say("rejected: timing does not fit (slots must fit inside the round)"); return; }
    portENTER_CRITICAL(&cfg_mux);
    cfg = *n;
    cfg.cfg_ver++;
    portEXIT_CRITICAL(&cfg_mux);
    if (round_changed) restart_sync_timer();
    show_cfg();
}

static void handle_cmd(char *line)
{
    sync_pkt_t n = cfg;
    unsigned a, b, c, d;
    unsigned long v;
    char word[16];

    if (strncmp(line, "show", 4) == 0) { show_cfg(); return; }
    if (sscanf(line, "round %lu", &v) == 1) {
        n.round_us = (uint32_t)v;
        commit(&n, true);
        return;
    }
    if (sscanf(line, "slots %u %u %u %u", &a, &b, &c, &d) == 4) {
        n.beacon_t0_us = (uint16_t)a; n.beacon_slot_us = (uint16_t)b;
        n.report_t0_us = (uint16_t)c; n.report_slot_us = (uint16_t)d;
        commit(&n, false);
        return;
    }
    if (sscanf(line, "rate %u", &a) == 1) {
        n.report_rate = (uint8_t)a;
        commit(&n, false);
        return;
    }
    if (sscanf(line, "relay %15s", word) == 1) {
        if (strcmp(word, "all") == 0) {
            for (int i = 0; i < NUM_NODES; i++) n.relay_mask[i] = (uint8_t)(0x0F & ~(1u << i));
            commit(&n, false);
            return;
        }
        if (strcmp(word, "default") == 0) {
            n.relay_mask[0] = DEF_RELAY_N0; n.relay_mask[1] = DEF_RELAY_N1;
            n.relay_mask[2] = DEF_RELAY_N2; n.relay_mask[3] = DEF_RELAY_N3;
            commit(&n, false);
            return;
        }
        char *end;
        unsigned long node = strtoul(word, &end, 10);
        const char *p = line + strlen("relay ");
        while (*p && *p != ' ') p++;
        unsigned long mask = strtoul(p, NULL, 0);
        if (*end == 0 && node < NUM_NODES && mask <= 0x0F) {
            n.relay_mask[node] = (uint8_t)(mask & ~(1u << node));
            commit(&n, false);
            return;
        }
    }
    say("unknown command. try: show | round <us> | slots a b c d | relay <node> <mask> | relay all|default | rate <0-4>");
}

static void cmd_task(void *arg)
{
    (void)arg;
    char line[96];
    int n = 0;
    uint8_t ch;
    while (1) {
        if (uart_read_bytes(UART_NUM_0, &ch, 1, pdMS_TO_TICKS(50)) <= 0) continue;
        if (ch == '\n' || ch == '\r') {
            if (n > 0) { line[n] = 0; handle_cmd(line); n = 0; }
        } else if (n < (int)sizeof(line) - 1) {
            line[n++] = (char)ch;
        }
    }
}

// ---------------------------------------------------------------------------
// Init
// ---------------------------------------------------------------------------
static void wifi_init(void)
{
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    wifi_init_config_t wcfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&wcfg));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    ESP_ERROR_CHECK(esp_wifi_set_bandwidth(WIFI_IF_STA, WIFI_BW_HT40));
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
    ESP_ERROR_CHECK(esp_wifi_set_channel(WIFI_CHANNEL, (WIFI_SECOND_ABOVE ? WIFI_SECOND_CHAN_ABOVE : WIFI_SECOND_CHAN_BELOW)));
    ESP_ERROR_CHECK(esp_wifi_set_mac(WIFI_IF_STA, (uint8_t *)CENTRAL_MAC));
}

static void espnow_init(void)
{
    ESP_ERROR_CHECK(esp_now_init());
    ESP_ERROR_CHECK(esp_now_register_recv_cb(recv_cb));

    esp_now_peer_info_t bpeer = {0};
    memcpy(bpeer.peer_addr, BROADCAST_MAC, 6);
    bpeer.channel = WIFI_CHANNEL;
    bpeer.ifidx = WIFI_IF_STA;
    bpeer.encrypt = false;
    ESP_ERROR_CHECK(esp_now_add_peer(&bpeer));
    // SYNC at 6 Mbps OFDM: short on air, robust. (Nodes ignore its CSI by MAC.)
    esp_now_rate_config_t rc = {
        .phymode = WIFI_PHY_MODE_11G, .rate = WIFI_PHY_RATE_6M, .ersu = false, .dcm = false,
    };
    ESP_ERROR_CHECK(esp_now_set_peer_rate_config(bpeer.peer_addr, &rc));
}

static void uart_init(void)
{
    ESP_ERROR_CHECK(uart_driver_install(UART_NUM_0, 512, 8192, 0, NULL, 0));
    ESP_ERROR_CHECK(uart_set_baudrate(UART_NUM_0, PC_BAUD));
}

void app_main(void)
{
    g_reset_reason = (uint8_t)esp_reset_reason();
    cfg_defaults();

    // The queue must exist before ESP-NOW can deliver a frame: nodes that were still running
    // (coasting) when the central rebooted send reports during our init, and enqueue() on a
    // NULL queue handle crashed the central (reset_reason=4 = PANIC seen at 13:05:23).
    txq = xQueueCreate(TX_QUEUE_LEN, sizeof(fr_item_t));

    ESP_ERROR_CHECK(nvs_flash_init());
    wifi_init();
    espnow_init();
    uart_init();
    esp_log_level_set("*", ESP_LOG_NONE);    // from here the serial line carries frames only

    say("central v2 boot reset_reason=%u proto=%u baud=%u", g_reset_reason, PROTO_VER, PC_BAUD);
    show_cfg();

    xTaskCreatePinnedToCore(printer_task, "printer", 4096, NULL, 5, NULL, 1);
    xTaskCreatePinnedToCore(cmd_task, "cmd", 4096, NULL, 4, NULL, 1);

    esp_timer_create_args_t a = {
        .callback = sync_timer_cb, .name = "sync",
        .dispatch_method = ESP_TIMER_TASK, .skip_unhandled_events = true,
    };
    ESP_ERROR_CHECK(esp_timer_create(&a, &sync_timer));
    restart_sync_timer();
}
