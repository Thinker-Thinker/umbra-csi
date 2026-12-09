"""
csi_logger_v2.py — logs the v2 central node's binary stream and watches its health.

    python csi_logger_v2.py COM5
    python csi_logger_v2.py COM5 --out run1

Files written (next to each other):
  <out>.bin          every received frame, losslessly (decode with analyze_v2.py / csi_export.py)
  <out>_events.csv   timestamped events (reboots, stalls, drops, text from the central ...)

While it runs (Windows): press ONE KEY to drop a label marker, no Enter needed:
  r = walk_right   l = walk_left   e = walk_end   (edit KEY_LABELS below)
Press ':' to type a command for the central, then Enter:
  show | round <us> | slots <b_t0> <b_slot> <r_t0> <r_slot> | relay <node> <mask>
  relay all | relay default | rate <0-4>
Example for a 12-link reciprocity run:   round 40000    then    relay all

One program per serial port: close idf.py monitor / other loggers first.
"""

import argparse
import csv
import os
import struct
import sys
import queue
import threading
import time
from datetime import datetime

import serial  # pip install pyserial

try:
    import numpy as np          # only needed for the live movement indicator
except ImportError:
    np = None

# Single-key label markers (edit freely). Each press writes a MARK event with its exact time.
KEY_LABELS = {"r": "walk_right", "l": "walk_left", "e": "walk_end"}

import csi_frames as F

FILE_MAGIC = b"CSI2BIN\n"
REC = struct.Struct("<dB")          # pc_time (float64), payload length
STALL_S = 2.0


def open_port(port, baud):
    ser = serial.Serial(port, baud, timeout=0.1, dsrdtr=False, rtscts=False)
    ser.dtr = False
    ser.rts = False
    return ser


class Link:
    __slots__ = ("n", "last_t", "last_round", "missing", "stalled", "win", "miss_win")

    def __init__(self):
        self.n = 0
        self.last_t = None
        self.last_round = None
        self.missing = 0
        self.stalled = False
        self.win = []
        self.miss_win = []      # (time, missing rounds) in the last few seconds


GRID_PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,user-scalable=no">
<title>CSI position pad</title><style>
html,body{margin:0;height:100%;background:#111;color:#eee;font-family:system-ui,sans-serif;-webkit-user-select:none;user-select:none}
#top{height:7%;display:flex;align-items:center;justify-content:center;font-size:5vmin}
#g{height:61%;display:grid;gap:1.2vmin;padding:1.2vmin;box-sizing:border-box;grid-template-columns:repeat(__COLS__,1fr);grid-template-rows:repeat(__ROWS__,1fr)}
button{font-size:9vmin;font-weight:700;border:0;border-radius:2vmin;background:#2b3a55;color:#fff;touch-action:manipulation}
button.on{background:#2e9e5b}
#oth,#bot{height:16%;display:flex;gap:1.2vmin;padding:0 1.2vmin 1.2vmin;box-sizing:border-box}
#oth button{flex:1;font-size:5vmin;background:#7a5a1e}#oth button.on{background:#d68910}
#bot button{flex:1;font-size:5vmin;background:#6b3a3a}#bot button.on{background:#c0392b}
#err{position:fixed;left:0;right:0;top:0;background:#c0392b;text-align:center;font-size:4vmin;display:none}
</style></head><body><div id="err">not saved: no connection to the logger</div>
<div id="top">tap where you are</div><div id="g"></div>
<div id="oth"><button data-c="OTHER_L">someone passes &larr;</button><button data-c="OTHER_R">someone passes &rarr;</button><button data-c="OTHER_E">they are gone</button></div>
<div id="bot"><button data-c="OUT">OUT of area</button><button data-c="UNDO">wrong tap</button></div>
<script>
const cols=__COLS__,rows=__ROWS__,g=document.getElementById('g'),hdr=document.getElementById('top'),err=document.getElementById('err');
for(let r=1;r<=rows;r++)for(let c=0;c<cols;c++){const b=document.createElement('button');b.dataset.c=String.fromCharCode(65+c)+r;b.textContent=b.dataset.c;g.appendChild(b);}
document.querySelectorAll('button').forEach(b=>b.addEventListener('pointerdown',e=>{e.preventDefault();
  fetch('/tap?c='+b.dataset.c+'&n='+Date.now(),{cache:'no-store'}).then(r=>{if(!r.ok)throw 0;err.style.display='none';
    document.querySelectorAll('button').forEach(x=>x.classList.remove('on'));b.classList.add('on');
    hdr.textContent=b.dataset.c=='UNDO'?'last tap cancelled':b.dataset.c.startsWith('OTHER')?(b.dataset.c=='OTHER_E'?'passer-by gone':'passer-by marked'):'at '+b.dataset.c;
    if(b.dataset.c.startsWith('OTHER')){b.classList.remove('on');document.querySelectorAll('#oth button').forEach(x=>x.classList.remove('on'));if(b.dataset.c!='OTHER_E')b.classList.add('on');}if(navigator.vibrate)navigator.vibrate(40);
  }).catch(()=>{err.style.display='block';});}));
</script></body></html>"""


def start_grid_server(marks, cols, rows, port):
    """Serve a tap pad (phone or this PC's browser). Every tap becomes a MARK 'pos_<cell>'
    stamped with THIS PC's clock, the same clock the CSI records use."""
    import http.server
    import socket
    page = GRID_PAGE.replace("__COLS__", str(cols)).replace("__ROWS__", str(rows)).encode()
    valid = {chr(65 + c) + str(r) for c in range(cols) for r in range(1, rows + 1)} | {"OUT", "UNDO"}
    # Someone ELSE crossing: same labels as the r / l / e keys, so the dataset builder cuts them out.
    other = {"OTHER_L": "walk_left", "OTHER_R": "walk_right", "OTHER_E": "walk_end"}

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path.startswith("/tap"):
                cell = self.path.split("c=", 1)[-1].split("&", 1)[0] if "c=" in self.path else ""
                if cell in other:
                    marks.put((other[cell], time.time()))
                    self.send_response(204)
                elif cell in valid:
                    marks.put(("pos_" + cell, time.time()))
                    self.send_response(204)
                else:
                    self.send_response(400)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)

    srv = http.server.ThreadingHTTPServer(("0.0.0.0", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    ip = "?"
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
    except Exception:
        pass
    print(f"Position pad:  on this PC  http://localhost:{port}    on a phone (same Wi-Fi/hotspot as this PC)  http://{ip}:{port}")
    return srv


class MotionDetector:
    """Live "movement / no movement" from how much each link's amplitude changes over 2 s.

    The first CAL_S seconds (area EMPTY) set each link's quiet level. After that a link is
    "active" when its change level is above RATIO x its quiet level, and movement is declared
    when at least MIN_LINKS links are active in 2 of the last 3 seconds. On the 15 Nov 2026
    recordings this rule gave about 95% balanced accuracy for walking vs not walking
    (about 97% of walking seconds detected, 6-8% false alarms)."""
    CAL_S, WIN_S, RATIO, MIN_LINKS, SKIP_S = 20.0, 2.0, 1.5, 3, 3.0

    def __init__(self):
        self.buf = {}            # link -> list of (time, normalised amplitude vector)
        self.cal = {}            # link -> list of levels seen during calibration
        self.base = None
        self.t0 = None
        self.hist = []
        self.state = False

    def add(self, key, now, data):
        if self.t0 is None:
            self.t0 = now
        d = np.frombuffer(data, dtype=np.int8).astype(np.float32).reshape(-1, 2)
        a = np.hypot(d[:, 0], d[:, 1])
        m = float(a.mean())
        if m > 0:
            self.buf.setdefault(key, []).append((now, a / m))

    def tick(self, now):
        """Call once a second. Returns (text for the status line, 'start' | 'end' | None)."""
        if self.t0 is None:
            return "", None
        lev = {}
        for k, b in self.buf.items():
            b[:] = [x for x in b if now - x[0] <= self.WIN_S]
            if len(b) >= 30:
                lev[k] = float(np.stack([x[1] for x in b]).std(0).mean())
        age = now - self.t0
        if self.base is None:
            if age > self.SKIP_S:
                for k, v in lev.items():
                    self.cal.setdefault(k, []).append(v)
            if age < self.SKIP_S + self.CAL_S:
                return f"  [calibrating {max(0, self.SKIP_S + self.CAL_S - age):2.0f}s: keep the area EMPTY]", None
            self.base = {k: float(np.median(v)) for k, v in self.cal.items() if len(v) >= 5}
            return "  [calibrated]", None
        active = sum(1 for k, v in lev.items() if k in self.base and v > self.RATIO * self.base[k])
        self.hist = (self.hist + [active >= self.MIN_LINKS])[-3:]
        new = sum(self.hist) >= 2
        change = None
        if new != self.state:
            self.state = new
            change = "start" if new else "end"
        return ("  >>> MOVEMENT <<< " if new else "  still            ") + f"({active} links active)", change


def main():
    ap = argparse.ArgumentParser(description="Log + diagnose the v2 central node.")
    ap.add_argument("port", help="serial port of the CENTRAL node, e.g. COM5")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--out", default=None, help="output base name (no extension)")
    ap.add_argument("--motion", action="store_true",
                    help="show the live movement indicator (off by default; needs the area empty for the first 25 s)")
    ap.add_argument("--grid", default=None, metavar="COLSxROWS",
                    help="serve a tap pad for position labels, e.g. --grid 3x3 (cells A1..C3)")
    ap.add_argument("--grid-port", type=int, default=8765)
    ap.add_argument("--cmd", action="append", default=[], metavar="TEXT",
                    help='command sent to the central after start, e.g. --cmd "round 40000" (repeatable)')
    args = ap.parse_args()

    base = args.out or f"csi_v2_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    base = os.path.splitext(base)[0]
    bin_path, ev_path = base + ".bin", base + "_events.csv"

    print(f"Opening {args.port} @ {args.baud} ...")
    try:
        ser = open_port(args.port, args.baud)
    except serial.SerialException as e:
        print(f"Failed to open {args.port}: {e}")
        sys.exit(1)
    print(f"frames -> {bin_path}\nevents -> {ev_path}\nCtrl+C to stop.\n")

    ser_lock = threading.Lock()
    state = {"ser": ser, "typing": False}

    marks = queue.Queue()

    def send_cmd(line):
        try:
            with ser_lock:
                state["ser"].write((line + "\n").encode("ascii", errors="ignore"))
        except Exception as e:  # port may be reconnecting
            print(f"\n(could not send: {e})")

    def stdin_loop():
        """Fallback (no single-key support): type a line + Enter. '# text' = marker, else command."""
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                marks.put(line[1:].strip())
            else:
                send_cmd(line)

    kstate = {"t": 0.0, "timer": None, "warned": False}
    cen_rssi = ""
    cmd_todo = list(args.cmd)
    cmd_at = time.time() + 2.5          # the central reboots when the port opens; give it time

    def key_loop(getch):
        """Single-key markers, no Enter. ':' starts a command line for the central (Enter sends it)."""
        while True:
            ch = getch()
            if ch == "\x03":                       # Ctrl+C arrives as a character here
                import _thread
                _thread.interrupt_main()
                return
            if ch in ("\x00", "\xe0"):             # arrow / function key: swallow its second code
                getch()
                continue
            if ch == ":":
                state["typing"] = True
                print("\ncommand> ", end="", flush=True)
                buf = ""
                while True:
                    c = getch()
                    if c in ("\r", "\n"):
                        break
                    if c == "\x03":
                        import _thread
                        _thread.interrupt_main()
                        return
                    if c == "\x08":
                        if buf:
                            buf = buf[:-1]
                            print("\b \b", end="", flush=True)
                        continue
                    if c in ("\x00", "\xe0"):
                        getch()
                        continue
                    if c == "\x1b":                # Esc cancels
                        buf = ""
                        break
                    buf += c
                    print(c, end="", flush=True)
                print()
                state["typing"] = False
                if buf.strip():
                    send_cmd(buf.strip())
                continue
            k = ch.lower()
            label = KEY_LABELS.get(k) or (f"key_{k}" if k.isalnum() else None)
            # A real key press stands alone. Several characters within a few ms = pasted text
            # (for example a command pasted without pressing ':' first): drop the whole burst.
            now_k = time.time()
            burst = now_k - kstate["t"] < 0.08
            kstate["t"] = now_k
            if kstate["timer"] is not None:
                kstate["timer"].cancel()
                kstate["timer"] = None
            if burst:
                if not kstate["warned"]:
                    kstate["warned"] = True
                    print("\n(pasted text ignored. To send a command press ':' first, or start the logger with --cmd)")
                continue
            kstate["warned"] = False
            if label:
                kstate["timer"] = threading.Timer(0.1, marks.put, args=((label, now_k),))
                kstate["timer"].daemon = True
                kstate["timer"].start()

    try:
        import msvcrt                               # Windows: keys without Enter
        threading.Thread(target=key_loop, args=(msvcrt.getwch,), daemon=True).start()
        print("Keys (no Enter):  " + "   ".join(f"{k} = {v}" for k, v in KEY_LABELS.items())
              + "   any other letter/digit = key_<x>   : = type a command for the central")
    except ImportError:
        threading.Thread(target=stdin_loop, daemon=True).start()
        print("Type '# text' + Enter for a marker, or a command + Enter.")

    if args.grid:
        try:
            gc, gr = (int(v) for v in args.grid.lower().split("x"))
            assert 1 <= gc <= 8 and 1 <= gr <= 8
            start_grid_server(marks, gc, gr, args.grid_port)
        except Exception as e:
            print(f"(position pad not started: {e})")

    motion = None
    if args.motion:
        if np is None:
            print("(live movement indicator off: pip install numpy to enable it)")
        else:
            motion = MotionDetector()
            print("Movement indicator: keep the area EMPTY for the first ~25 s (calibration).")

    parser = F.FrameParser()
    links = {}
    node_last = {}          # node -> last status dict
    cen_last = None
    total_bytes = 0
    win_bytes = []          # (t, bytes)
    n_csi = 0
    last_print = 0.0

    fb = open(bin_path, "wb")
    fb.write(FILE_MAGIC)
    fe = open(ev_path, "w", newline="")
    we = csv.writer(fe)
    we.writerow(["pc_time", "wallclock", "event", "detail"])

    def event(kind, detail, ts=None):
        ts = ts or time.time()
        clock = datetime.fromtimestamp(ts).strftime("%H:%M:%S")
        detail = "".join(ch for ch in str(detail) if ch.isprintable())
        we.writerow([f"{ts:.3f}", clock, kind, detail])
        fe.flush()
        print(f"\n[{clock}] {kind}: {detail}")

    try:
        while True:
            try:
                data = state["ser"].read(4096)
            except (serial.SerialException, OSError) as e:
                event("PC_DISCONNECT", e)
                try:
                    state["ser"].close()
                except Exception:
                    pass
                while True:
                    time.sleep(1)
                    try:
                        with ser_lock:
                            state["ser"] = open_port(args.port, args.baud)
                        event("PC_RECONNECT", "port is back")
                        break
                    except serial.SerialException:
                        continue
                continue

            if cmd_todo and time.time() >= cmd_at:
                send_cmd(cmd_todo.pop(0))
                cmd_at = time.time() + 0.4
            while not marks.empty():
                mk = marks.get()
                if isinstance(mk, tuple):
                    event("MARK", mk[0], mk[1])
                else:
                    event("MARK", mk)
            now = time.time()
            if data:
                total_bytes += len(data)
                win_bytes.append((now, len(data)))
                for payload in parser.feed(data):
                    fb.write(REC.pack(now, len(payload)) + payload)
                    typ = payload[0]

                    if typ == F.FR_CSI and len(payload) == F.CSI_LEN:
                        n_csi += 1
                        c = F.decode_csi(payload)
                        key = (c["rx"], c["tx"])
                        lk = links.setdefault(key, Link())
                        if lk.stalled:
                            event("LINK_RESUMED", f"N{key[0]}<-N{key[1]} after {now - lk.last_t:.1f}s")
                            lk.stalled = False
                        if lk.last_round is not None:
                            d = (c["round"] - lk.last_round) & 0xFFFF
                            # d >= 500 is not loss: the central restarted its round counter
                            # (logger start) or the link was down (reported as LINK_STALL).
                            if 1 < d < 500:
                                lk.missing += d - 1
                                lk.miss_win.append((now, d - 1))
                        lk.last_round = c["round"]
                        lk.last_t = now
                        lk.n += 1
                        lk.win.append(now)
                        if motion is not None:
                            motion.add(key, now, c["data"])

                    elif typ == F.FR_NODE_STATUS and len(payload) in (F.NODE_ST.size, F.NODE_ST_V2_SIZE):
                        s = F.decode_node_status(payload)
                        prev = node_last.get(s["node"])
                        if prev and s["uptime_ms"] < prev["uptime_ms"]:
                            event("NODE_REBOOT", f"node {s['node']} rebooted (uptime {prev['uptime_ms']/1000:.0f}s -> "
                                  f"{s['uptime_ms']/1000:.0f}s). reset reason now: {F.reset_name(s['reset'])}")
                        if prev:
                            if s["resyncs"] > prev["resyncs"]:
                                event("NODE_LOST_SYNC", f"node {s['node']} lost sync {s['resyncs']-prev['resyncs']}x")
                            if s["send_fail"] - prev["send_fail"] > 5:
                                event("NODE_SEND_FAIL", f"node {s['node']} +{s['send_fail']-prev['send_fail']} failed report sends in 1s")
                            if s["report_overrun"] > prev["report_overrun"]:
                                event("NODE_OVERRUN", f"node {s['node']} ran out of report-slot time")
                        elif s["reset"] not in (1, 3):
                            event("NODE_SEEN", f"node {s['node']} first status; boot reason {F.reset_name(s['reset'])}")
                        node_last[s["node"]] = s

                    elif typ == F.FR_CENTRAL_STATUS and len(payload) in (F.CEN_ST.size, F.CEN_ST_OLD_SIZE):
                        s = F.decode_central_status(payload)
                        if any(s["node_rssi"]):
                            cen_rssi = "  central hears " + " ".join(f"N{i}:{v}" if v else f"N{i}:--" for i, v in enumerate(s["node_rssi"]))
                        if cen_last and s["uptime_ms"] < cen_last["uptime_ms"]:
                            event("CENTRAL_REBOOT", f"central rebooted. reset reason: {F.reset_name(s['reset'])}")
                        if cen_last:
                            if s["q_drop"] > cen_last["q_drop"]:
                                event("CENTRAL_Q_DROP", f"central dropped {s['q_drop']-cen_last['q_drop']} frames (serial queue full)")
                            if s["rx_bad"] > cen_last["rx_bad"]:
                                event("CENTRAL_RX_BAD", f"{s['rx_bad']-cen_last['rx_bad']} malformed frames from nodes")
                            if s["sync_fail"] > cen_last["sync_fail"]:
                                event("CENTRAL_SYNC_FAIL", f"{s['sync_fail']-cen_last['sync_fail']} SYNC send errors")
                        cen_last = s

                    elif typ == F.FR_TEXT:
                        event("CENTRAL_TEXT", F.decode_text(payload))

            # stall watchdog (runs even when no data arrives)
            for key, lk in links.items():
                if lk.last_t is not None and not lk.stalled and now - lk.last_t > STALL_S:
                    lk.stalled = True
                    event("LINK_STALL", f"N{key[0]}<-N{key[1]} no records for >{STALL_S:.0f}s")

            if now - last_print > 1.0:
                last_print = now
                win_bytes = [x for x in win_bytes if now - x[0] <= 5]
                load = sum(b for _, b in win_bytes) / 5.0 / F.SERIAL_BYTES_PER_S * 100
                parts = []
                for key in sorted(links):
                    lk = links[key]
                    lk.win = [t for t in lk.win if now - t <= 5]
                    lk.miss_win = [x for x in lk.miss_win if now - x[0] <= 5]
                    miss = sum(m for _, m in lk.miss_win)
                    tot = len(lk.win) + miss
                    loss = 100.0 * miss / tot if tot else 0.0      # loss over the LAST 5 s
                    parts.append(f"{key[0]}<-{key[1]}:{len(lk.win)/5:4.1f}/s({loss:.0f}%lost)")
                bad = f" crc_err={parser.bad_crc}" if parser.bad_crc else ""
                if motion is not None:
                    mtxt, mchange = motion.tick(now)
                    if mchange == "start":
                        event("MOTION_START", "movement detected")
                    elif mchange == "end":
                        event("MOTION_END", "no movement")
                    bad += mtxt
                bad += cen_rssi
                if not state["typing"]:
                    print(f"\r{n_csi} rec  line {load:3.0f}%  " + "  ".join(parts) + bad + "   ", end="", flush=True)
                fb.flush()

    except KeyboardInterrupt:
        print(f"\n\nStopped. {n_csi} CSI records, {parser.frames} frames, {parser.bad_crc} CRC errors, "
              f"{parser.skipped} bytes skipped -> {bin_path}")
    finally:
        fb.close()
        fe.close()
        try:
            state["ser"].close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
