"""
csi_frames.py — shared decoder for the v2 central->PC binary stream.

Frame on the wire:  A5 5A | len | payload[len] | crc16 (big-endian)
crc16 = CRC-16/CCITT-FALSE over (len + payload).  payload[0] = frame type.
The parser resynchronises on the magic bytes, so ROM boot text, garbage and
corrupted frames are skipped without losing the following good frames.
"""

import binascii
import struct

MAGIC = b"\xA5\x5A"
FR_CSI, FR_NODE_STATUS, FR_CENTRAL_STATUS, FR_TEXT = 3, 4, 5, 6
KEEP_PAIRS = 118

CSI_HDR = struct.Struct("<BBHBbbBHH")                    # 12 bytes
CSI_LEN = CSI_HDR.size + KEEP_PAIRS * 2                  # 248
NODE_ST = struct.Struct("<BBBBIHHHHH4HHHHHHHHH")          # 42 bytes (v3)
NODE_ST_V2_SIZE = 34                                       # older recordings
CEN_ST = struct.Struct("<BBBBIHHIIIIIHH4b")              # 40 bytes
CEN_ST_OLD_SIZE = 36                                       # recordings made before 16 Nov 2026

RESET_REASONS = {0: "UNKNOWN", 1: "POWERON", 2: "EXT_PIN", 3: "SOFTWARE", 4: "PANIC",
                 5: "INT_WDT", 6: "TASK_WDT", 7: "WDT", 8: "DEEPSLEEP", 9: "BROWNOUT",
                 10: "SDIO"}

SERIAL_BYTES_PER_S = 921600 / 10.0                       # 8N1


def reset_name(code):
    return RESET_REASONS.get(code, f"CODE{code}")


class FrameParser:
    def __init__(self):
        self.buf = bytearray()
        self.bad_crc = 0
        self.skipped = 0          # bytes discarded while hunting for a frame
        self.frames = 0

    def feed(self, data):
        self.buf += data
        out = []
        while True:
            i = self.buf.find(MAGIC)
            if i < 0:
                keep = 1 if self.buf[-1:] == MAGIC[:1] else 0
                self.skipped += len(self.buf) - keep
                del self.buf[: len(self.buf) - keep]
                break
            if i > 0:
                self.skipped += i
                del self.buf[:i]
            if len(self.buf) < 3:
                break
            n = self.buf[2]
            if n == 0:
                del self.buf[:2]
                continue
            need = 3 + n + 2
            if len(self.buf) < need:
                break
            crc = binascii.crc_hqx(bytes(self.buf[2:3 + n]), 0xFFFF)
            if crc == (self.buf[3 + n] << 8 | self.buf[4 + n]):
                out.append(bytes(self.buf[3:3 + n]))
                del self.buf[:need]
                self.frames += 1
            else:
                self.bad_crc += 1
                del self.buf[:2]          # step past this false/corrupt magic
        return out


def make_frame(payload):
    """Build a frame (used by tests / simulators)."""
    body = bytes([len(payload)]) + payload
    crc = binascii.crc_hqx(body, 0xFFFF)
    return MAGIC + body + bytes([crc >> 8, crc & 0xFF])


def decode_csi(p):
    (typ, cfg_ver, rnd, link, rssi, noise, flags, phase, seq) = CSI_HDR.unpack_from(p, 0)
    return {"cfg_ver": cfg_ver, "round": rnd, "rx": link >> 4, "tx": link & 0xF,
            "rssi": rssi, "noise": noise, "flags": flags, "phase_us": phase, "seq": seq,
            "data": p[CSI_HDR.size:CSI_HDR.size + KEEP_PAIRS * 2]}


def decode_node_status(p):
    p = bytes(p) + b"\0" * (NODE_ST.size - len(p))      # tolerate the 34-byte v2 status
    v = NODE_ST.unpack_from(p, 0)
    return {"node": v[1], "reset": v[2], "cfg_ver": v[3], "uptime_ms": v[4], "round": v[5],
            "sync_miss": v[6], "resyncs": v[7], "beacons": v[8], "send_fail": v[9],
            "cap_ok": list(v[10:14]), "gate_reject": v[14], "late_max_us": v[15],
            "report_overrun": v[16], "late_skip": v[17],
            "report_late_us": v[18], "sync_lat_us": v[19], "send_max_us": v[20], "send_avg_us": v[21]}


def decode_central_status(p):
    p = bytes(p) + b"\0" * (CEN_ST.size - len(p))       # tolerate the older 36-byte status
    v = CEN_ST.unpack_from(p, 0)
    return {"node_rssi": list(v[14:18]), "cfg_ver": v[1], "reset": v[2], "proto": v[3], "uptime_ms": v[4], "round": v[5],
            "sync_fail": v[6], "rx_csi": v[7], "rx_status": v[8], "rx_bad": v[9],
            "q_drop": v[10], "tx_frames": v[11], "jitter_max_us": v[12], "q_hwm": v[13]}


def decode_text(p):
    return bytes(p[1:]).decode("ascii", errors="replace")
