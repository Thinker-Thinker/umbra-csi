// csi_proto.h — shared by the central and sensing-node firmware (v2).
// The two copies in sensing_node/main and central/main MUST be identical.
#pragma once
#include <stdint.h>
#include <stddef.h>

#define PROTO_VER      3
#define WIFI_CHANNEL   11            // primary channel (kept at 11 on purpose: must work in a busy band)
#define WIFI_SECOND_ABOVE 0          // HT40 secondary channel: 1 = above the primary, 0 = below
#define NUM_NODES      4

// ---------------------------------------------------------------------------
// Addresses
// ---------------------------------------------------------------------------
// MACs the radios are forced to at boot (last byte = node id; central = 0x0A).
static const uint8_t CENTRAL_MAC[6]   = {0x1a,0x00,0x00,0x00,0x00,0x0A};
static const uint8_t BROADCAST_MAC[6] = {0xFF,0xFF,0xFF,0xFF,0xFF,0xFF};
static const uint8_t PEER_MACS[NUM_NODES][6] = {
    {0x1a,0x00,0x00,0x00,0x00,0x00},
    {0x1a,0x00,0x00,0x00,0x00,0x01},
    {0x1a,0x00,0x00,0x00,0x00,0x02},
    {0x1a,0x00,0x00,0x00,0x00,0x03},
};

// ---------------------------------------------------------------------------
// Default timing (all of this can be changed live from the PC; see central)
//
//   0.0 ms         central SYNC (round number + config). Nodes anchor on its
//                  hardware receive timestamp.
//   1.0 .. 5.0     four 1 ms beacon slots: node0, node1, node2, node3.
//   5.0 .. 6.0     guard.
//   6.0 .. 18.0    six 2.0 ms report slots, ONE record each (relay map decides who
//                  sends which; a node's two records sit in different slots, never
//                  back to back: slot order = pass 0: every node's first record in node
//                  order, pass 1: every node's second record, ...).
//   18.0 .. 19.2   status slot (one node per round, each node about once a second).
//   19.2 .. 20.0   guard before the next SYNC.
// ---------------------------------------------------------------------------
#define DEF_ROUND_US        20000u   // 50 Hz per link
#define DEF_BEACON_T0_US     1000u
#define DEF_BEACON_SLOT_US   1000u
#define DEF_REPORT_T0_US     6000u
#define DEF_REPORT_SLOT_US   2000u   // width of ONE record slot
#define DEF_REPORT_RATE      0       // index into RATE_TABLE: 0 = 6 Mbps (robust at room distances; 24 Mbps failed)

// Which senders' captures each node relays to the central (bit j = node j).
// Default: all 6 unique links once each. Nodes 0 and 1 carry two records each (they sit next to
// the central in the 16 Nov 2026 layout, so their reports rarely need retries); 2 and 3 carry one.
//   N0 <- N2,N3   N1 <- N0,N3   N2 <- N1   N3 <- N2      slot order: N0 N1 N2 N0 N1 N3
#define DEF_RELAY_N0   ((1u<<2)|(1u<<3))
#define DEF_RELAY_N1   ((1u<<0)|(1u<<3))
#define DEF_RELAY_N2   (1u<<1)
#define DEF_RELAY_N3   (1u<<2)

// ---------------------------------------------------------------------------
// CSI geometry
// ---------------------------------------------------------------------------
// ESP32 HT40 CSI buffer = 384 int8: 64 LLTF pairs then 128 HT-LTF pairs
// (imag, real). We relay only the 118 HT-LTF subcarriers that were non-zero in
// >99% of 8,000+ frames of the 13 Nov capture (pair indices 64..191 minus
// 123..132, which are zero in 1-50% of frames). Result: 236 bytes.
#define CSI_RAW_LEN   384
#define KEEP_PAIRS    118
#define KEEP_BYTES    (KEEP_PAIRS * 2)

static const uint8_t KEEP_IDX[KEEP_PAIRS] = {
    64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79,
    80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95,
    96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,
    112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 133, 134, 135, 136, 137,
    138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153,
    154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169,
    170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185,
    186, 187, 188, 189, 190, 191,
};

// ---------------------------------------------------------------------------
// Over-the-air messages (first byte = type)
// ---------------------------------------------------------------------------
#define MSG_SYNC         1
#define MSG_BEACON       2
#define MSG_CSI          3
#define MSG_NODE_STATUS  4

// ESP-NOW report PHY rates selectable by `rate <idx>`:
//   0=6M 1=12M 2=24M 3=36M 4=48M   (802.11g OFDM, 20 MHz)
#define RATE_TABLE_LEN 5

typedef struct __attribute__((packed)) {
    uint8_t  type;            // MSG_SYNC
    uint8_t  proto;           // PROTO_VER
    uint8_t  cfg_ver;         // bumps whenever any setting below changes
    uint8_t  report_rate;     // index into RATE_TABLE
    uint16_t round;           // round counter (wraps; PC unwraps)
    uint32_t round_us;
    uint16_t beacon_t0_us;
    uint16_t beacon_slot_us;
    uint16_t report_t0_us;
    uint16_t report_slot_us;
    uint8_t  relay_mask[NUM_NODES];
} sync_pkt_t;                 // 1+1+1+1+2+4+8+4 = 22 bytes

typedef struct __attribute__((packed)) {
    uint8_t  type;            // MSG_BEACON
    uint8_t  node;
    uint16_t round;
} beacon_pkt_t;

// One CSI capture. 12-byte header + 236 data bytes = 248 (<= 250 ESP-NOW v1).
typedef struct __attribute__((packed)) {
    uint8_t  type;            // MSG_CSI
    uint8_t  cfg_ver;
    uint16_t round;           // round in which the beacon was captured
    uint8_t  link;            // (rx_node << 4) | tx_node
    int8_t   rssi;
    int8_t   noise;           // noise floor, dBm
    uint8_t  flags;           // bit0: captured in a coasted round (SYNC missed)
    uint16_t phase_us;        // capture time since the round's SYNC (hw clock)
    uint16_t seq;             // per-node record counter (loss detection)
    uint8_t  data[KEEP_BYTES];// KEEP_PAIRS x (imag, real) int8
} csi_pkt_t;

// Node health, sent about once a second from the node's own report slot.
typedef struct __attribute__((packed)) {
    uint8_t  type;            // MSG_NODE_STATUS
    uint8_t  node;
    uint8_t  reset_reason;    // esp_reset_reason_t at boot (9 = brownout)
    uint8_t  cfg_ver;
    uint32_t uptime_ms;
    uint16_t round;
    uint16_t sync_miss;       // rounds coasted because a SYNC was missed
    uint16_t resyncs;         // times sync was lost completely
    uint16_t beacons_sent;
    uint16_t send_fail;       // report sends that failed / timed out
    uint16_t cap_ok[NUM_NODES];   // accepted captures per sender
    uint16_t gate_reject;     // peer frames rejected by the slot gate
    uint16_t beacon_late_max_us;  // worst beacon-timer lateness since last status
    uint16_t report_overrun;  // records skipped for lack of slot time
    uint16_t late_skip;       // beacons skipped (timer target already past)
    uint16_t report_late_max_us;  // worst lateness of a report slot start since last status
    uint16_t sync_lat_max_us;     // worst SYNC-callback delay beyond the best seen since last status
    uint16_t send_us_max;         // slowest record send (esp_now_send -> callback) since last status
    uint16_t send_us_avg;         // average record send time since last status
} node_status_t;
_Static_assert(sizeof(node_status_t) == 42, "node_status_t must be 42 bytes");

// ---------------------------------------------------------------------------
// Central -> PC serial framing
//   0xA5 0x5A | len (1 byte) | payload[len] | crc16 (big-endian)
//   crc16 = CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) over len+payload.
//   payload[0] = frame type.
// ---------------------------------------------------------------------------
#define FR_MAGIC0        0xA5
#define FR_MAGIC1        0x5A
#define FR_CSI           MSG_CSI          // payload = csi_pkt_t
#define FR_NODE_STATUS   MSG_NODE_STATUS  // payload = node_status_t
#define FR_CENTRAL_STATUS 5               // payload = central_status_t
#define FR_TEXT          6                // payload = 6, ascii text

typedef struct __attribute__((packed)) {
    uint8_t  type;            // FR_CENTRAL_STATUS
    uint8_t  cfg_ver;
    uint8_t  reset_reason;
    uint8_t  proto;
    uint32_t uptime_ms;
    uint16_t round;           // current SYNC round counter
    uint16_t sync_fail;       // esp_now_send() errors for SYNC
    uint32_t rx_csi;          // CSI records received from nodes
    uint32_t rx_status;
    uint32_t rx_bad;          // wrong size / unknown type
    uint32_t q_drop;          // dropped because the serial queue was full
    uint32_t tx_frames;       // frames written to the PC
    uint16_t sync_jitter_max_us;  // worst deviation of SYNC period
    uint16_t q_hwm;           // deepest the serial queue got
    int8_t   node_rssi[NUM_NODES];  // average RSSI (dBm) of each node's reports at the central since
                                    // the last status; 0 = nothing heard from that node
} central_status_t;
_Static_assert(sizeof(central_status_t) == 40, "central_status_t must be 40 bytes");

static inline uint16_t csi_crc16(const uint8_t *d, size_t n)
{
    uint16_t crc = 0xFFFF;
    while (n--) {
        crc ^= (uint16_t)(*d++) << 8;
        for (int i = 0; i < 8; i++)
            crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x1021) : (uint16_t)(crc << 1);
    }
    return crc;
}

_Static_assert(sizeof(csi_pkt_t)  == 248, "csi_pkt_t must be 248 bytes");
_Static_assert(sizeof(sync_pkt_t) == 22,  "sync_pkt_t must be 22 bytes");
