// SENSING NODE v2 — one binary for all four boards.
//
// The node's ID is looked up from the board's factory MAC (BOARD_FACTORY_MAC
// below), so you build ONCE and flash the same image to every board.
//
// Per round (default 20 ms, set by the central's SYNC):
//   SYNC rx   -> anchor the round on the SYNC's hardware receive timestamp
//   my beacon slot  -> broadcast a tiny beacon; the other three nodes capture CSI
//   others' slots   -> capture CSI of their beacons (gated by slot + MAC + broadcast)
//   my report slot  -> send the captures I am assigned to relay (relay_mask)
//                      to the central, one capture per ESP-NOW frame
// If a SYNC is missed the node coasts on its own clock for a few rounds.

#include <string.h>
#include <stdio.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "driver/gptimer.h"
#include "esp_attr.h"
#include "esp_now.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_timer.h"
#include "esp_log.h"
#include "esp_mac.h"
#include "esp_system.h"
#include "nvs_flash.h"
#include "csi_proto.h"

static const char *TAG = "NODE";

// ===========================================================================
// FILL THESE IN: factory MAC of each board (what `esptool.py read_mac` or the
// boot log prints), in node order 0..3. Until a board's MAC is here it will
// print its own MAC every second and refuse to run.
// ===========================================================================
static const uint8_t BOARD_FACTORY_MAC[NUM_NODES][6] = {
    {0x70,0x4b,0xca,0x13,0xac,0xac},   // node 0
    {0x70,0x4b,0xca,0x16,0x40,0x78},   // node 1
    {0x70,0x4b,0xca,0x16,0x7d,0x5c},   // node 2
    {0x70,0x4b,0xca,0x16,0x41,0x64},   // node 3
};
// Bring-up escape hatch: set to 0..3 to ignore the table (like the old
// "edit NODE_ID per board" way). Leave at -1 for the universal build.
#define FORCE_NODE_ID  (-1)

// Set to 0 if your IDF's wifi_csi_info_t has no `dmac` field (compile error);
// the slot gate alone still rejects report frames.
#define CSI_HAVE_DMAC  1

// Tuning that is not worth sending over the air.
#define BEACON_OFFSET_US    100   // send this long after the slot starts
// Beacons arrive ~0.5-1.4 ms after the nominal slot start (SYNC callback latency +
// send latency; measured 1611-2388 us for slot 0). The sender is identified by MAC and
// broadcast-ness, so a wide gate is safe; it only has to exclude ambient/report traffic.
// Measured tail (322 s run): arrivals up to 3.5 ms after SYNC for slot 0, i.e. the old
// 1500 us margin still clipped late beacons (channel-busy deferral). Widened to 4000.
#define BEACON_GATE_EXTRA_US 4000 // accept a capture this long after the slot ends
// Must stay well below beacon_t0 + BEACON_OFFSET_US (1100 us), otherwise a coasted
// round has already missed the early beacon slots by the time it is scheduled.
#define COAST_GRACE_US       500  // wait this long past expected SYNC before coasting
#define MAX_COAST_ROUNDS    50    // then declare sync lost
#define SEND_BUDGET_US       700  // do not start a report frame with less time than this left
#define REPORT_TAIL_GUARD_US 800  // stop reporting this long before the next SYNC
#define STATUS_PERIOD_MS    1000
// Timing-critical work (beacon TX, report TX) runs in ONE task pinned to core 1 (the Wi-Fi
// stack lives on core 0). It is woken TIMER_LEAD_US early by a hardware timer whose interrupt
// is also on core 1, then spins on the esp_timer clock until the exact target. The old
// esp_timer-task scheme measured 1.2-1.9 ms of typical worst-case lateness per second (the
// Wi-Fi task at higher priority on the same core), which made neighbouring beacons collide
// and pushed node 3's report start past the point where its second record still fits.
#define TX_CORE              1
#define TX_TASK_PRIO         24
#define TIMER_LEAD_US        500
#define SPIN_MAX_US          1500
#define NB_BEACON            0x1
#define NB_REPORT            0x2

static const wifi_phy_rate_t RATE_TABLE[RATE_TABLE_LEN] = {
    WIFI_PHY_RATE_6M, WIFI_PHY_RATE_12M, WIFI_PHY_RATE_24M,
    WIFI_PHY_RATE_36M, WIFI_PHY_RATE_48M,
};

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------
static uint8_t g_id = 0xFF;
static uint8_t g_reset_reason = 0;

static sync_pkt_t cfg;                        // last adopted config (sched task writes)
static bool have_cfg = false;

// Fields the CSI callback reads (updated by the sched task).
static volatile uint32_t sync_ts_hw = 0;      // hw rx timestamp of last SYNC
static volatile uint16_t sync_round = 0;
static volatile bool     synced = false;
static volatile uint32_t g_round_us = DEF_ROUND_US;
static volatile uint32_t g_beacon_t0 = DEF_BEACON_T0_US;
static volatile uint32_t g_beacon_slot = DEF_BEACON_SLOT_US;

typedef struct {
    volatile bool valid;
    uint16_t round;
    uint16_t phase_us;
    int8_t   rssi, noise;
    uint8_t  flags;
    uint8_t  data[KEEP_BYTES];
} cap_t;
static cap_t cap[NUM_NODES];

static struct {
    uint16_t sync_miss, resyncs, beacons, send_fail, gate_reject;
    uint16_t cap_ok[NUM_NODES];
    uint16_t report_overrun, late_skip;
    volatile uint32_t beacon_late_max, report_late_max, sync_lat_max, send_us_max, send_us_sum, send_n;
} st;

// Scheduling
typedef enum { EV_SYNC, EV_COAST } ev_kind_t;
typedef struct { ev_kind_t kind; uint32_t ts_hw; int64_t t_cb; sync_pkt_t pkt; } ev_msg_t;
static QueueHandle_t evq;
static esp_timer_handle_t coast_timer;
static TaskHandle_t tx_task_h = NULL;
static gptimer_handle_t hw_beacon = NULL, hw_report = NULL;
// This node's report events for the current round (built by the sched task each round).
#define MAX_EVENTS 16
#define EV_STATUS  0xFF
typedef struct { int64_t target; uint8_t link; } rep_ev_t;
static rep_ev_t rev[MAX_EVENTS];
static volatile int rev_n = 0, rev_idx = 0;
static SemaphoreHandle_t send_sem;
static volatile bool report_waiting = false;

static volatile int64_t beacon_target = 0;
static volatile int64_t report_slot_end = 0;
static volatile uint16_t report_round = 0;
static volatile uint16_t cur_round = 0;
static int64_t  cur_anchor = 0;
static int      missed = 0;
static uint16_t rec_seq = 0;

// SYNC receive-time filter (maps hw timestamp -> esp_timer time)
static bool     off_valid = false;
static uint32_t off_est = 0;

// ---------------------------------------------------------------------------
// Node ID from factory MAC
// ---------------------------------------------------------------------------
static void resolve_node_id(void)
{
    uint8_t mac[6];
    esp_read_mac(mac, ESP_MAC_WIFI_STA);   // factory (efuse) MAC, before we override it
#if FORCE_NODE_ID >= 0
    g_id = FORCE_NODE_ID;
    ESP_LOGW(TAG, "FORCE_NODE_ID=%d (factory MAC %02X:%02X:%02X:%02X:%02X:%02X)",
             g_id, mac[0], mac[1], mac[2], mac[3], mac[4], mac[5]);
    return;
#endif
    for (int i = 0; i < NUM_NODES; i++) {
        if (memcmp(mac, BOARD_FACTORY_MAC[i], 6) == 0) {
            g_id = (uint8_t)i;
            ESP_LOGI(TAG, "Factory MAC %02X:%02X:%02X:%02X:%02X:%02X -> node %d",
                     mac[0], mac[1], mac[2], mac[3], mac[4], mac[5], g_id);
            return;
        }
    }
    while (1) {
        ESP_LOGE(TAG, "UNKNOWN BOARD: factory MAC %02X:%02X:%02X:%02X:%02X:%02X is not in "
                 "BOARD_FACTORY_MAC. Add it, rebuild, reflash.",
                 mac[0], mac[1], mac[2], mac[3], mac[4], mac[5]);
        vTaskDelay(pdMS_TO_TICKS(1000));
    }
}

// ---------------------------------------------------------------------------
// CSI capture (runs in the Wi-Fi task: keep it short)
// ---------------------------------------------------------------------------
static void wifi_csi_cb(void *ctx, wifi_csi_info_t *info)
{
    (void)ctx;
    if (!info || !info->buf || !synced) return;

    int j = -1;
    for (int k = 0; k < NUM_NODES; k++) {
        if (k != g_id && memcmp(info->mac, PEER_MACS[k], 6) == 0) { j = k; break; }
    }
    if (j < 0) return;                       // ambient traffic, the central, or garbage

#if CSI_HAVE_DMAC
    // Beacons are broadcast. A peer's unicast report to the central is not a beacon.
    // (Expected and frequent during report windows, so it is not counted.)
    if (memcmp(info->dmac, BROADCAST_MAC, 6) != 0) return;
#endif
    if (info->len != CSI_RAW_LEN) { st.gate_reject++; return; }

    uint32_t dt = (uint32_t)info->rx_ctrl.timestamp - sync_ts_hw;   // modular
    uint32_t rnd = g_round_us;
    if (dt > 100u * rnd) { st.gate_reject++; return; }               // before the SYNC / stale
    uint32_t k  = dt / rnd;
    uint32_t ph = dt % rnd;
    uint32_t s0 = g_beacon_t0 + (uint32_t)j * g_beacon_slot;
    if (ph < s0 || ph >= s0 + g_beacon_slot + BEACON_GATE_EXTRA_US) {
        st.gate_reject++;
        return;
    }

    cap_t *c = &cap[j];
    c->valid = false;
    c->round = (uint16_t)(sync_round + k);
    c->phase_us = (uint16_t)ph;
    c->rssi = info->rx_ctrl.rssi;
    c->noise = info->rx_ctrl.noise_floor;
    c->flags = (k > 0) ? 1 : 0;
    const int8_t *b = info->buf;
    for (int i = 0; i < KEEP_PAIRS; i++) {
        c->data[2 * i]     = (uint8_t)b[2 * KEEP_IDX[i]];
        c->data[2 * i + 1] = (uint8_t)b[2 * KEEP_IDX[i] + 1];
    }
    c->valid = true;
    st.cap_ok[j]++;
}

static void promisc_cb(void *buf, wifi_promiscuous_pkt_type_t type) { (void)buf; (void)type; }

// ---------------------------------------------------------------------------
// ESP-NOW callbacks
// ---------------------------------------------------------------------------
static void recv_cb(const esp_now_recv_info_t *info, const uint8_t *data, int len)
{
    if (len == (int)sizeof(sync_pkt_t) && data[0] == MSG_SYNC &&
        memcmp(info->src_addr, CENTRAL_MAC, 6) == 0 && info->rx_ctrl) {
        ev_msg_t m;
        m.kind = EV_SYNC;
        m.ts_hw = (uint32_t)info->rx_ctrl->timestamp;
        m.t_cb = esp_timer_get_time();
        memcpy(&m.pkt, data, sizeof(sync_pkt_t));
        xQueueSend(evq, &m, 0);
    }
}

static volatile esp_now_send_status_t last_send_status = ESP_NOW_SEND_SUCCESS;

static void send_cb(const uint8_t *mac, esp_now_send_status_t status)
{
    (void)mac;
    if (report_waiting) {
        last_send_status = status;      // counted by send_and_wait()
        xSemaphoreGive(send_sem);
    }
}

// ---------------------------------------------------------------------------
// Timers
// ---------------------------------------------------------------------------
// Hardware-timer alarms (ISR on core 1) wake the tx task shortly before a target time.
static bool IRAM_ATTR hw_alarm_cb(gptimer_handle_t t, const gptimer_alarm_event_data_t *ev, void *user)
{
    (void)ev;
    BaseType_t woken = pdFALSE;
    if (tx_task_h) xTaskNotifyFromISR(tx_task_h, (uint32_t)(uintptr_t)user, eSetBits, &woken);
    return woken == pdTRUE;
}

static void arm_hw(gptimer_handle_t h, uint32_t bit, int64_t target)
{
    if (!tx_task_h || !h) return;
    int64_t now = esp_timer_get_time();
    int64_t fire = target - TIMER_LEAD_US;
    if (fire <= now + 100) {                 // too close for the timer: wake the task now
        xTaskNotify(tx_task_h, bit, eSetBits);
        return;
    }
    gptimer_alarm_config_t ac = { .alarm_count = (uint64_t)fire, .reload_count = 0 };
    ac.flags.auto_reload_on_alarm = false;
    gptimer_set_alarm_action(h, &ac);        // re-arms (replaces any pending alarm)
}

static gptimer_handle_t make_hw_timer(uint32_t bit)
{
    gptimer_handle_t h = NULL;
    gptimer_config_t c = { .clk_src = GPTIMER_CLK_SRC_DEFAULT, .direction = GPTIMER_COUNT_UP,
                           .resolution_hz = 1000000 };
    ESP_ERROR_CHECK(gptimer_new_timer(&c, &h));
    gptimer_event_callbacks_t cbs = { .on_alarm = hw_alarm_cb };
    ESP_ERROR_CHECK(gptimer_register_event_callbacks(h, &cbs, (void *)(uintptr_t)bit));
    ESP_ERROR_CHECK(gptimer_enable(h));      // interrupt is allocated on THIS core (core 1)
    // Make the 1 MHz counter read the esp_timer clock, so targets can be used directly.
    ESP_ERROR_CHECK(gptimer_set_raw_count(h, (uint64_t)esp_timer_get_time()));
    ESP_ERROR_CHECK(gptimer_start(h));
    return h;
}

static inline void spin_until(int64_t target)
{
    int64_t lim = esp_timer_get_time() + SPIN_MAX_US;
    int64_t t;
    while ((t = esp_timer_get_time()) < target && t < lim) { }
}

static void coast_timer_cb(void *arg)
{
    (void)arg;
    ev_msg_t m = { .kind = EV_COAST };
    xQueueSend(evq, &m, 0);
}

static void arm(esp_timer_handle_t t, int64_t target, int64_t now)
{
    esp_timer_stop(t);                       // ok if it was not running
    int64_t d = target - now;
    if (d < 1) d = 1;
    esp_timer_start_once(t, (uint64_t)d);
}

// ---------------------------------------------------------------------------
// Scheduler task
// ---------------------------------------------------------------------------
static void apply_rate(uint8_t idx)
{
    if (idx >= RATE_TABLE_LEN) idx = DEF_REPORT_RATE;
    esp_now_rate_config_t rc = {
        .phymode = WIFI_PHY_MODE_11G, .rate = RATE_TABLE[idx], .ersu = false, .dcm = false,
    };
    esp_err_t e = esp_now_set_peer_rate_config(CENTRAL_MAC, &rc);
    if (e != ESP_OK) ESP_LOGW(TAG, "set report rate failed: %s", esp_err_to_name(e));
}

// One report slot per relayed record. The slot ORDER is chosen so that each node's records are
// as far apart as possible (maximise the smallest cyclic gap between a node's own slots; ties
// resolve to the lexicographically first order). Default map (2,1,2,1 records) gives
// N0 N1 N2 N0 N3 N2. Every node runs the same deterministic search on the same relay masks, so
// they all agree without extra messages. Above 8 records the search is skipped and records go
// out in passes (every node's 1st record, then every node's 2nd, ...).
#define MAX_SLOTS 12
static uint8_t seq[MAX_SLOTS];
static int seq_n = 0;
static uint8_t dfs_cur[MAX_SLOTS], dfs_bestseq[MAX_SLOTS];
static int dfs_rem[NUM_NODES], dfs_cnt[NUM_NODES], dfs_n, dfs_best;

static int seq_score(const uint8_t *q, int n)
{
    int best = 1000;
    for (int node = 0; node < NUM_NODES; node++) {
        if (dfs_cnt[node] < 2) continue;
        int first = -1, prev = -1, mg = 1000;
        for (int i = 0; i < n; i++) {
            if (q[i] != node) continue;
            if (prev >= 0 && i - prev < mg) mg = i - prev;
            if (first < 0) first = i;
            prev = i;
        }
        if (first + n - prev < mg) mg = first + n - prev;
        if (mg < best) best = mg;
    }
    return best;
}

static void dfs_seq(int pos)
{
    if (pos == dfs_n) {
        int sc = seq_score(dfs_cur, dfs_n);
        if (sc > dfs_best) { dfs_best = sc; memcpy(dfs_bestseq, dfs_cur, dfs_n); }
        return;
    }
    for (int n = 0; n < NUM_NODES; n++) {
        if (dfs_rem[n] == 0) continue;
        dfs_rem[n]--;
        dfs_cur[pos] = (uint8_t)n;
        dfs_seq(pos + 1);
        dfs_rem[n]++;
    }
}

static void compute_sequence(void)
{
    int tot = 0, maxc = 0;
    for (int n = 0; n < NUM_NODES; n++) {
        dfs_cnt[n] = dfs_rem[n] = __builtin_popcount(cfg.relay_mask[n] & 0x0Fu & ~(1u << n));
        tot += dfs_cnt[n];
        if (dfs_cnt[n] > maxc) maxc = dfs_cnt[n];
    }
    if (tot > MAX_SLOTS) tot = MAX_SLOTS;          // cfg_ok() on the central keeps this from happening
    dfs_n = tot;
    if (tot <= 8) {
        dfs_best = -1;
        dfs_seq(0);
        memcpy(seq, dfs_bestseq, tot);
    } else {
        int k = 0;
        for (int p = 0; p < maxc; p++)
            for (int n = 0; n < NUM_NODES && k < tot; n++)
                if (p < dfs_cnt[n]) seq[k++] = (uint8_t)n;
    }
    seq_n = tot;
}

static void build_events(int64_t anchor)
{
    int ne = 0, mine = 0;
    uint8_t m = cfg.relay_mask[g_id] & 0x0Fu & ~(1u << g_id);
    for (int s = 0; s < seq_n; s++) {
        if (seq[s] != g_id || ne >= MAX_EVENTS - 1) continue;
        int k = 0, link = 0;                       // the mine-th link this node relays
        for (int j = 0; j < NUM_NODES; j++) {
            if (!(m & (1u << j))) continue;
            if (k++ == mine) { link = j; break; }
        }
        mine++;
        rev[ne].target = anchor + cfg.report_t0_us + (int64_t)s * cfg.report_slot_us;
        rev[ne].link = (uint8_t)link;
        ne++;
    }
    // Status: one node per round, each node about once a second, in the tail after the records.
    uint32_t period = (uint32_t)((STATUS_PERIOD_MS * 1000u) / cfg.round_us);
    if (period == 0) period = 1;
    if ((cur_round % period) == g_id % period && ne < MAX_EVENTS) {
        rev[ne].target = anchor + cfg.report_t0_us + (int64_t)seq_n * cfg.report_slot_us;
        rev[ne].link = EV_STATUS;
        ne++;
    }
    rev_idx = 0;
    rev_n = ne;
}

static void begin_round(int64_t anchor)
{
    int64_t now = esp_timer_get_time();
    cur_anchor = anchor;
    beacon_target = anchor + cfg.beacon_t0_us + (int64_t)g_id * cfg.beacon_slot_us + BEACON_OFFSET_US;
    build_events(anchor);
    // A node's records may run past its own slot (CSMA simply queues the next node's frames
    // behind them); the hard stop is just before the next SYNC. A per-slot stop dropped the
    // second record of the two-record nodes (N3<-N1 lost 20-25% in the 13:05 run).
    report_slot_end = anchor + (int64_t)cfg.round_us - REPORT_TAIL_GUARD_US;
    report_round = cur_round;

    if (beacon_target > now) arm_hw(hw_beacon, NB_BEACON, beacon_target);
    else st.late_skip++;
    if (rev_n > 0 && rev[0].target > now) arm_hw(hw_report, NB_REPORT, rev[0].target);
    arm(coast_timer, anchor + cfg.round_us + COAST_GRACE_US, now);
}

static bool log_cfg_pending = false;

static void adopt_cfg(const sync_pkt_t *p)
{
    bool rate_changed = !have_cfg || p->report_rate != cfg.report_rate;
    memcpy(&cfg, p, sizeof(cfg));
    have_cfg = true;
    g_round_us = cfg.round_us;
    g_beacon_t0 = cfg.beacon_t0_us;
    g_beacon_slot = cfg.beacon_slot_us;
    if (rate_changed) apply_rate(cfg.report_rate);
    compute_sequence();
    log_cfg_pending = true;     // logged AFTER the round is scheduled (printing is slow)
}

static void handle_sync(const ev_msg_t *m)
{
    if (m->pkt.proto != PROTO_VER) return;
    if (!have_cfg || m->pkt.cfg_ver != cfg.cfg_ver) adopt_cfg(&m->pkt);

    // We coasted past this round, but its SYNC was merely late (not lost): undo the miss.
    if (synced && missed > 0 && m->pkt.round == cur_round && st.sync_miss > 0) st.sync_miss--;

    // Map the hw timestamp into the esp_timer clock, trimming callback latency
    // with a running minimum (the least-delayed SYNC is the most truthful).
    uint32_t off = (uint32_t)m->t_cb - m->ts_hw;
    if (!off_valid) { off_est = off; off_valid = true; }
    int32_t d = (int32_t)(off - off_est);
    if (d < 0) { off_est = off; d = 0; }
    else if (d > 0) off_est += 1;                     // slow leak so we can follow drift
    if ((uint32_t)d > st.sync_lat_max) st.sync_lat_max = (uint32_t)d;
    int64_t anchor = m->t_cb - d;

    sync_ts_hw = m->ts_hw;
    sync_round = m->pkt.round;
    cur_round = m->pkt.round;
    bool first = !synced;
    synced = true;
    missed = 0;
    begin_round(anchor);

    // Console printing at 115200 takes ~10 ms, so only do it after scheduling.
    if (first) ESP_LOGI(TAG, "Synced (round %u)", cur_round);
    if (log_cfg_pending) {
        log_cfg_pending = false;
        ESP_LOGI(TAG, "cfg v%u: round=%luus beacon %u+%uus report %u+%uus rate=%u relay=%02X",
                 cfg.cfg_ver, (unsigned long)cfg.round_us, cfg.beacon_t0_us, cfg.beacon_slot_us,
                 cfg.report_t0_us, cfg.report_slot_us, cfg.report_rate, cfg.relay_mask[g_id]);
    }
}

static void handle_coast(void)
{
    if (!synced) return;
    missed++;
    st.sync_miss++;
    if (missed > MAX_COAST_ROUNDS) {
        synced = false;
        st.resyncs++;
        ESP_LOGW(TAG, "Lost sync (no SYNC for %d rounds)", missed);
        return;
    }
    cur_round++;
    begin_round(cur_anchor + cfg.round_us);
}

static void sched_task(void *arg)
{
    (void)arg;
    ev_msg_t m;
    while (1) {
        if (xQueueReceive(evq, &m, portMAX_DELAY) != pdTRUE) continue;
        if (m.kind == EV_SYNC) handle_sync(&m);
        else handle_coast();
    }
}

// ---------------------------------------------------------------------------
// Report task
// ---------------------------------------------------------------------------
static bool send_and_wait(const void *pkt, size_t len)
{
    xSemaphoreTake(send_sem, 0);             // drain any stale give
    last_send_status = ESP_NOW_SEND_SUCCESS;
    report_waiting = true;
    esp_err_t e = esp_now_send(CENTRAL_MAC, (const uint8_t *)pkt, len);
    if (e != ESP_OK) { st.send_fail++; report_waiting = false; return false; }
    // The callback normally returns within ~1 ms and wakes us immediately. The timeout is only a
    // safety net: a 1-tick timeout expires at the NEXT 10 ms tick boundary, which can be well
    // under 1 ms away, and used to report delivered frames as failures (seen in the 12:11-12:12
    // run: ~40 "failures"/s while the central still received 49 records/s).
    bool got = xSemaphoreTake(send_sem, 3) == pdTRUE;
    report_waiting = false;
    if (!got || last_send_status != ESP_NOW_SEND_SUCCESS) {   // real failure: no callback or no ACK
        st.send_fail++;
        return false;
    }
    return true;
}

static void send_status(uint16_t rnd)
{
    node_status_t s;
    memset(&s, 0, sizeof(s));
    s.type = MSG_NODE_STATUS;
    s.node = g_id;
    s.reset_reason = g_reset_reason;
    s.cfg_ver = cfg.cfg_ver;
    s.uptime_ms = (uint32_t)(esp_timer_get_time() / 1000);
    s.round = rnd;
    s.sync_miss = st.sync_miss;
    s.resyncs = st.resyncs;
    s.beacons_sent = st.beacons;
    s.send_fail = st.send_fail;
    for (int j = 0; j < NUM_NODES; j++) s.cap_ok[j] = st.cap_ok[j];
    s.gate_reject = st.gate_reject;
    uint32_t late = st.beacon_late_max;
    s.beacon_late_max_us = late > 65535 ? 65535 : (uint16_t)late;
    s.report_overrun = st.report_overrun;
    s.late_skip = st.late_skip;
    st.beacon_late_max = 0;
    uint32_t v;
    v = st.report_late_max; s.report_late_max_us = v > 65535 ? 65535 : (uint16_t)v; st.report_late_max = 0;
    v = st.sync_lat_max;    s.sync_lat_max_us    = v > 65535 ? 65535 : (uint16_t)v; st.sync_lat_max = 0;
    v = st.send_us_max;     s.send_us_max        = v > 65535 ? 65535 : (uint16_t)v; st.send_us_max = 0;
    s.send_us_avg = st.send_n ? (uint16_t)(st.send_us_sum / st.send_n) : 0;
    st.send_us_sum = 0; st.send_n = 0;
    send_and_wait(&s, sizeof(s));
}

static void do_beacon(void)
{
    int64_t target = beacon_target;
    spin_until(target);
    int64_t late = esp_timer_get_time() - target;
    if (late > (int64_t)st.beacon_late_max) st.beacon_late_max = (uint32_t)late;
    beacon_pkt_t b = { .type = MSG_BEACON, .node = g_id, .round = report_round };
    if (esp_now_send(BROADCAST_MAC, (uint8_t *)&b, sizeof(b)) == ESP_OK) st.beacons++;
}

static void do_report_event(void)
{
    int idx = rev_idx;
    if (idx >= rev_n) return;
    rep_ev_t e = rev[idx];
    uint16_t rnd = report_round;
    int64_t end = report_slot_end;

    spin_until(e.target);
    int64_t late = esp_timer_get_time() - e.target;
    if (late > (int64_t)st.report_late_max) st.report_late_max = (uint32_t)late;

    if (e.link == EV_STATUS) {
        if (esp_timer_get_time() + SEND_BUDGET_US <= end) send_status(rnd);
    } else {
        cap_t *c = &cap[e.link];
        if (c->valid && c->round == rnd) {                    // else: no beacon heard this round
            if (esp_timer_get_time() + SEND_BUDGET_US > end) {
                st.report_overrun++;
            } else {
                csi_pkt_t pkt;
                pkt.type = MSG_CSI;
                pkt.cfg_ver = cfg.cfg_ver;
                pkt.round = c->round;
                pkt.link = (uint8_t)((g_id << 4) | e.link);
                pkt.rssi = c->rssi;
                pkt.noise = c->noise;
                pkt.flags = c->flags;
                pkt.phase_us = c->phase_us;
                pkt.seq = rec_seq++;
                memcpy(pkt.data, c->data, KEEP_BYTES);
                c->valid = false;
                int64_t t_s = esp_timer_get_time();
                send_and_wait(&pkt, sizeof(pkt));
                uint32_t dur = (uint32_t)(esp_timer_get_time() - t_s);
                if (dur > st.send_us_max) st.send_us_max = dur;
                st.send_us_sum += dur;
                st.send_n++;
            }
        }
    }
    // Next event of the same round (a new round's SYNC re-arms from event 0 itself).
    if (report_round == rnd && rev_idx == idx) {
        rev_idx = idx + 1;
        if (rev_idx < rev_n) arm_hw(hw_report, NB_REPORT, rev[rev_idx].target);
    }
}

static void tx_task(void *arg)
{
    (void)arg;
    hw_beacon = make_hw_timer(NB_BEACON);
    hw_report = make_hw_timer(NB_REPORT);
    tx_task_h = xTaskGetCurrentTaskHandle();
    while (1) {
        uint32_t bits = 0;
        xTaskNotifyWait(0, 0xFFFFFFFFu, &bits, portMAX_DELAY);
        if (bits & NB_BEACON) do_beacon();
        if (bits & NB_REPORT) do_report_event();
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
    ESP_ERROR_CHECK(esp_wifi_set_mac(WIFI_IF_STA, (uint8_t *)PEER_MACS[g_id]));
}

static void csi_init(void)
{
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous(true));
    wifi_promiscuous_filter_t filter = { .filter_mask = WIFI_PROMIS_FILTER_MASK_ALL };
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous_filter(&filter));
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous_rx_cb(promisc_cb));

    wifi_csi_config_t csi_cfg = {
        .lltf_en = true, .htltf_en = true, .stbc_htltf2_en = true,
        .ltf_merge_en = true, .channel_filter_en = false, .manu_scale = false,
    };
    ESP_ERROR_CHECK(esp_wifi_set_csi_config(&csi_cfg));
    ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(wifi_csi_cb, NULL));
    ESP_ERROR_CHECK(esp_wifi_set_csi(true));
}

static void espnow_init(void)
{
    ESP_ERROR_CHECK(esp_now_init());
    ESP_ERROR_CHECK(esp_now_register_recv_cb(recv_cb));
    ESP_ERROR_CHECK(esp_now_register_send_cb(send_cb));

    esp_now_peer_info_t bpeer = {0};
    memcpy(bpeer.peer_addr, BROADCAST_MAC, 6);
    bpeer.channel = WIFI_CHANNEL;
    bpeer.ifidx = WIFI_IF_STA;
    bpeer.encrypt = false;
    ESP_ERROR_CHECK(esp_now_add_peer(&bpeer));
    // Beacons must be HT40 so every capture is the full 384-byte HT40 CSI.
    esp_now_rate_config_t brate = {
        .phymode = WIFI_PHY_MODE_HT40, .rate = WIFI_PHY_RATE_MCS0_LGI, .ersu = false, .dcm = false,
    };
    ESP_ERROR_CHECK(esp_now_set_peer_rate_config(bpeer.peer_addr, &brate));

    esp_now_peer_info_t cpeer = {0};
    memcpy(cpeer.peer_addr, CENTRAL_MAC, 6);
    cpeer.channel = WIFI_CHANNEL;
    cpeer.ifidx = WIFI_IF_STA;
    cpeer.encrypt = false;
    ESP_ERROR_CHECK(esp_now_add_peer(&cpeer));
    apply_rate(DEF_REPORT_RATE);             // central can change it via SYNC later
}

void app_main(void)
{
    g_reset_reason = (uint8_t)esp_reset_reason();
    ESP_LOGW(TAG, "BOOT reset_reason=%d (9 = brownout)", g_reset_reason);

    // Queues/semaphores first: recv_cb and send_cb can fire as soon as ESP-NOW starts.
    evq = xQueueCreate(16, sizeof(ev_msg_t));
    send_sem = xSemaphoreCreateBinary();

    ESP_ERROR_CHECK(nvs_flash_init());
    resolve_node_id();

    esp_timer_create_args_t a = { .dispatch_method = ESP_TIMER_TASK, .skip_unhandled_events = true };
    a.callback = coast_timer_cb;  a.name = "coast";  ESP_ERROR_CHECK(esp_timer_create(&a, &coast_timer));

    xTaskCreatePinnedToCore(tx_task,    "tx",    4096, NULL, TX_TASK_PRIO, NULL, TX_CORE);
    xTaskCreatePinnedToCore(sched_task, "sched", 4096, NULL, TX_TASK_PRIO - 1, NULL, TX_CORE);

    wifi_init();
    espnow_init();
    csi_init();

    ESP_LOGI(TAG, "Node %d running, waiting for SYNC...", g_id);
    // Nothing else to do: everything is event driven.
}
