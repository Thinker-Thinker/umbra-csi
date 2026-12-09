"""
align.py — live antenna / placement check you can watch on a phone while turning the nodes.

Run the logger as usual, then in a second window:
    python tools\\align.py check.bin                       # targets: built-in session 1 values
    python tools\\align.py check.bin --ref grid\\empty_a1.bin   # targets: from an empty recording
Open the printed address on the phone (same hotspot as the laptop) or http://localhost:8775.

Keep the area EMPTY while aligning. For every link the page shows the signal level now
(average of the last 3 s), the target, and the difference: green within 3 dB, amber 3-6 dB,
red beyond. Per node it shows how far off that node's links are on average, so the node with
the biggest number is the one to turn or move. It also shows how well the central hears
each node. Turn a node a little, wait 3-4 s for the numbers to settle, repeat.
"""
import argparse
import http.server
import json
import os
import socket
import struct
import sys
import threading
import time
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import csi_frames as F  # noqa: E402

REC = struct.Struct("<dB")
AVG_S = 3.0
# empty-room RSSI per link, session 1 of 17 Nov 2026 (relay map 0C,09,02,04)
DEFAULT_TARGET = {(0, 2): -58.8, (0, 3): -65.4, (1, 0): -65.9, (1, 3): -64.1, (2, 1): -48.1, (3, 2): -57.3}


def read_frames(f, buf):
    chunk = f.read(1 << 16)
    if chunk:
        buf += chunk
    out, i = [], 0
    while i + REC.size <= len(buf):
        t, ln = REC.unpack_from(buf, i)
        if i + REC.size + ln > len(buf):
            break
        out.append((t, bytes(buf[i + REC.size:i + REC.size + ln])))
        i += REC.size + ln
    del buf[:i]
    return out


def open_bin(path):
    while not os.path.exists(path):
        print(f"waiting for {path} ...")
        time.sleep(1)
    f = open(path, "rb")
    while True:
        head = f.read(8)
        if len(head) == 8:
            break
        time.sleep(0.2)
        f.seek(0)
    if head != b"CSI2BIN\n":
        sys.exit(f"{path} is not a csi_logger_v2 .bin file")
    return f


def targets_from(path):
    f = open_bin(path)
    buf = bytearray()
    sums = {}
    while True:
        fr = read_frames(f, buf)
        if not fr:
            break
        for _, p in fr:
            if p[0] == F.FR_CSI and len(p) == F.CSI_LEN:
                c = F.decode_csi(p)
                k = (c["rx"], c["tx"])
                s = sums.setdefault(k, [0.0, 0])
                s[0] += c["rssi"]
                s[1] += 1
    top = max(n for _, n in sums.values())
    return {k: v[0] / v[1] for k, v in sums.items() if v[1] > 0.5 * top}


PAGE = r"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Node alignment</title>
<style>
html,body{margin:0;background:#101216;color:#eee;font-family:system-ui,sans-serif}
h1{font-size:18px;margin:12px 14px 4px}.sub{color:#9aa;font-size:13px;margin:0 14px 10px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:10px;padding:0 12px 12px}
.card{border-radius:12px;padding:10px 12px;background:#1b1f27;border-left:8px solid #555}
.ok{border-color:#2ecc71}.mid{border-color:#f0b429}.bad{border-color:#e74c3c}
.name{font-size:15px;color:#bcd}.now{font-size:34px;font-weight:700;line-height:1.1}
.diff{font-size:20px;font-weight:700}.small{font-size:12px;color:#9aa}
#nodes .now{font-size:28px}
</style></head><body>
<h1>Node alignment <span id="age" class="small"></span></h1><div class="sub">Keep the area empty. Green = within 3 dB of the target. Turn the node with the biggest "off by" first, a little at a time, and wait 3-4 s.</div>
<h1>Nodes</h1><div class="grid" id="nodes"></div>
<h1>Links (receiver &larr; sender)</h1><div class="grid" id="links"></div>
<h1>Central hears</h1><div class="grid" id="cen"></div>
<script>
function cls(d){d=Math.abs(d);return d<=3?'ok':d<=6?'mid':'bad'}
async function tick(){try{const s=await (await fetch('/state',{cache:'no-store'})).json();
 document.getElementById('age').textContent=s.age<5?'live':'no data for '+s.age.toFixed(0)+' s';
 document.getElementById('links').innerHTML=s.links.map(l=>l.now==null?`<div class="card"><div class="name">${l.name}</div><div class="now">--</div></div>`:
  `<div class="card ${cls(l.diff)}"><div class="name">${l.name}</div><div class="now">${l.now.toFixed(1)}</div>
   <div class="diff">${l.diff>0?'+':''}${l.diff.toFixed(1)} dB</div><div class="small">target ${l.target.toFixed(1)} &middot; wobble ${l.sd.toFixed(1)}</div></div>`).join('');
 document.getElementById('nodes').innerHTML=s.nodes.map(n=>n.off==null?'':`<div class="card ${cls(n.off)}"><div class="name">node ${n.node}</div><div class="now">${n.off.toFixed(1)} dB</div><div class="small">average off by, over ${n.k} links</div></div>`).join('');
 document.getElementById('cen').innerHTML=s.central.map((v,i)=>`<div class="card ${v==null?'':(v>=-65?'ok':v>=-70?'mid':'bad')}"><div class="name">node ${i}</div><div class="now">${v==null?'--':v}</div><div class="small">dBm (aim for -65 or stronger)</div></div>`).join('');
}catch(e){document.getElementById('age').textContent='no connection to align.py';}
setTimeout(tick,700);}tick();
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser(description="live node alignment page")
    ap.add_argument("bin", help="the .bin the logger is writing now")
    ap.add_argument("--ref", help="an empty-room .bin to take the targets from (default: session 1 values)")
    ap.add_argument("--port", type=int, default=8775)
    a = ap.parse_args()
    target = targets_from(a.ref) if a.ref else dict(DEFAULT_TARGET)
    print("targets:", "  ".join(f"N{r}<-N{t} {v:.1f}" for (r, t), v in sorted(target.items())))
    hist = {k: deque() for k in target}
    state = {"central": [None] * 4, "last": 0.0}
    lock = threading.Lock()

    def snapshot():
        now = time.time()
        with lock:
            links, per_node = [], {}
            for (r, t), tg in sorted(target.items()):
                h = hist[(r, t)]
                while h and now - h[0][0] > 10.0:          # forget anything older than 10 s
                    h.popleft()
                if len(h) < 10:
                    links.append(dict(name=f"N{r} ← N{t}", now=None))
                    continue
                vals = [v for _, v in list(h)[-int(AVG_S * 50):]]   # the last ~3 s of records
                m = sum(vals) / len(vals)
                sd = (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5
                d = m - tg
                links.append(dict(name=f"N{r} ← N{t}", now=m, target=tg, diff=d, sd=sd))
                for n in (r, t):
                    per_node.setdefault(n, []).append(abs(d))
            nodes = [dict(node=n, off=(sum(v) / len(v)) if v else None, k=len(v))
                     for n, v in sorted(per_node.items())]
            return dict(links=links, nodes=nodes, central=state["central"], age=now - state["last"])

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *x):
            pass

        def do_GET(self):
            if self.path.startswith("/state"):
                body, ctype = json.dumps(snapshot()).encode(), "application/json"
            else:
                body, ctype = PAGE.encode(), "text/html; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = http.server.ThreadingHTTPServer(("0.0.0.0", a.port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    ip = "?"
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
    except Exception:
        pass
    print(f"Alignment page:  on this PC  http://localhost:{a.port}    on a phone  http://{ip}:{a.port}")

    f = open_bin(a.bin)
    f.seek(0, os.SEEK_END)          # live: start from now, not from the start of the file
    buf = bytearray()
    synced = False
    try:
        while True:
            chunk = f.read(1 << 16)
            if not chunk:
                time.sleep(0.05)
                continue
            buf += chunk
            if not synced:            # we joined mid-file: find the start of a record
                buf.clear()
                synced = True
                f.seek(_resync(f), os.SEEK_SET)
                continue
            i = 0
            while i + REC.size <= len(buf):
                t, ln = REC.unpack_from(buf, i)
                if i + REC.size + ln > len(buf):
                    break
                p = bytes(buf[i + REC.size:i + REC.size + ln])
                i += REC.size + ln
                now = time.time()
                if p and p[0] == F.FR_CSI and ln == F.CSI_LEN:
                    c = F.decode_csi(p)
                    k = (c["rx"], c["tx"])
                    if k in hist:
                        with lock:
                            hist[k].append((now, c["rssi"]))
                            state["last"] = now
                elif p and p[0] == F.FR_CENTRAL_STATUS and ln in (F.CEN_ST.size, getattr(F, "CEN_ST_OLD_SIZE", -1)):
                    s = F.decode_central_status(p)
                    nr = s.get("node_rssi")
                    if nr and any(nr):
                        state["central"] = [v if v else None for v in nr]
            del buf[:i]
    except KeyboardInterrupt:
        pass


def _resync(f):
    """Position of the next record boundary at or after the current end of the file."""
    end = f.tell()
    f.seek(8)
    pos = 8
    while True:
        head = f.read(REC.size)
        if len(head) < REC.size:
            return pos
        _, ln = REC.unpack(head)
        nxt = pos + REC.size + ln
        if nxt > end:
            return pos
        f.seek(nxt)
        pos = nxt


if __name__ == "__main__":
    main()
