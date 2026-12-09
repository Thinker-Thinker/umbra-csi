"""
live_map.py — real-time 2D map of presence, motion and position, in the browser.

LIVE (the logger keeps recording as usual; this follows the file it is writing):
    terminal 1:  python tools\\csi_logger_v2.py COM5 --out demo
    terminal 2:  python ml\\live_map.py --model site_model.pkl --follow demo.bin
    browser:     http://localhost:8770
  Keep the area EMPTY for the first 30 s (calibration), or pass --calib empty_a2.bin.

REPLAY (no hardware; a finished recording, shown at real speed with the taps as truth):
    python ml\\live_map.py --model model_s1.pkl --replay grid\\walk_2.bin --calib grid\\empty_a2.bin

The map updates five times a second as a smooth heat map:
the deep-red spot is where the person most likely is, fading out over the floor; the blue
ring (replay only) is where the taps say
the person really was.
"""
import argparse
import collections
import csv
import http.server
import json
import os
import pickle
import struct
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import csi_frames as F  # noqa: E402
from site_model import FEATURE_KEYS, reference, relative  # noqa: E402

HZ, WIN, NB = 50, 50, 16
LAG = 5                  # rounds to wait for late records before using a round
STEP_S = 0.2             # how often the map updates (each update still looks at the last 1 s)
EMA_NEW = 0.7            # weight of the newest estimate in the smoothing (higher = quicker, jumpier)
CAL_S = 30.0
REC = struct.Struct("<dB")
CELLS_XY = None


def bands(a):
    return np.stack([a[..., i * a.shape[-1] // NB:(i + 1) * a.shape[-1] // NB].mean(-1) for i in range(NB)], -1)


class FileReader:
    """Reads frames from a csi_logger_v2 .bin, following it as it grows."""

    def __init__(self, path):
        self.f = open(path, "rb")
        while True:
            head = self.f.read(8)
            if len(head) == 8:
                break
            time.sleep(0.2)
            self.f.seek(0)
        if head != b"CSI2BIN\n":
            sys.exit("not a csi_logger_v2 .bin file")
        self.buf = b""

    def frames(self):
        chunk = self.f.read(1 << 16)
        if chunk:
            self.buf += chunk
        out, i = [], 0
        while i + REC.size <= len(self.buf):
            t, ln = REC.unpack_from(self.buf, i)
            if i + REC.size + ln > len(self.buf):
                break
            out.append((t, self.buf[i + REC.size:i + REC.size + ln]))
            i += REC.size + ln
        self.buf = self.buf[i:]
        return out


class Truth:
    """Where the person really was, from the tap pad marks in the events file (replay only)."""

    def __init__(self, events_csv):
        self.taps = []
        if events_csv and os.path.exists(events_csv):
            for row in csv.DictReader(open(events_csv)):
                if row["event"] == "MARK" and row["detail"].startswith("pos_"):
                    c = row["detail"][4:]
                    if c == "UNDO":
                        if self.taps:
                            self.taps.pop()
                    else:
                        self.taps.append((float(row["pc_time"]), c))

    def at(self, t, lead=1.0):
        # taps come about 1 s before the person is really in the cell (same as grid_dataset.py)
        prev = [x for x in self.taps if x[0] + lead <= t]
        if not prev:
            return None
        c = prev[-1][1]
        return c if len(c) == 2 and c[0] in "ABC" else None


class Engine:
    def __init__(self, model, calib_path=None):
        self.m = model
        self.links = [tuple(l) for l in model["links"]]
        self.lid = {k: i for i, k in enumerate(self.links)}
        self.cells = model["cells"]
        self.geo = model.get("geometry") or __import__("sites").geometry("corridor")
        self.rounds = {}            # round -> [ (amp118, rawdB, rssi) or None ] * L
        self.latest = None
        self.last_used = None
        self.ref = None
        self.cal = []
        self.cal_start = None
        self.state = dict(mode="waiting for data", present=0.0, moving=0.0, probs=[0.0] * 9, est=None,
                          truth=None, t=0.0, link_rate=[0] * len(self.links), msg="")
        self.ema = None
        self.belief, self.belief_t = None, 0.0
        cx = np.array([["ABC".index(c[0]), int(c[1]) - 1] for c in self.cells])
        self.adj = np.abs(cx[:, None, :] - cx[None, :, :]).max(2)       # 0 same, 1 touching
        self.adj_n = (self.adj == 1).sum(1)
        self.rate_count = [0] * len(self.links)
        self.rate_t = None
        if calib_path:
            self.calibrate_from_file(calib_path)

    # ---------------------------------------------------------------- input
    def add(self, t, payload):
        if payload[0] != F.FR_CSI or len(payload) != F.CSI_LEN:
            return
        c = F.decode_csi(payload)
        k = self.lid.get((c["rx"], c["tx"]))
        if k is None:
            return
        r = c["round"]
        if self.latest is not None:
            d = (r - self.latest) & 0xFFFF
            if 0x8000 <= d < 0xFFFF - 1000:          # far backwards: the central restarted
                self.rounds.clear()
                self.latest = None
                self.last_used = None
        if self.latest is None or ((r - self.latest) & 0xFFFF) < 0x8000:
            self.latest = r
        d = np.frombuffer(c["data"], dtype=np.int8).astype(np.float32).reshape(-1, 2)
        a = np.hypot(d[:, 0], d[:, 1])
        mean = a.mean()
        if mean <= 0:
            return
        slot = self.rounds.setdefault(r, [None] * len(self.links))
        slot[k] = (a / mean, 20 * np.log10(mean), float(c["rssi"]))
        self.rate_count[k] += 1
        self.state["t"] = t

    # ---------------------------------------------------------------- windows
    def window(self, end_round):
        rs = [(end_round - WIN + 1 + i) & 0xFFFF for i in range(WIN)]
        L = len(self.links)
        amp = np.full((WIN, L, F.KEEP_PAIRS), np.nan, np.float32)
        raw = np.full((WIN, L), np.nan, np.float32)
        rssi = np.full((WIN, L), np.nan, np.float32)
        for i, r in enumerate(rs):
            slot = self.rounds.get(r)
            if not slot:
                continue
            for k, v in enumerate(slot):
                if v is not None:
                    amp[i, k], raw[i, k], rssi[i, k] = v
        for k in range(L):
            have = ~np.isnan(raw[:, k])
            if have.sum() < WIN // 2:
                return None
            idx = np.where(have)[0]
            for arr in (raw[:, k], rssi[:, k]):
                arr[~have] = np.interp(np.where(~have)[0], idx, arr[idx])
            for i in np.where(~have)[0]:
                j = idx[np.argmin(np.abs(idx - i))]
                amp[i, k] = amp[j, k]
        b = bands(amp)
        return dict(amp_mean=b.mean(0)[None], amp_std=b.std(0)[None], pow_std=raw.std(0)[None],
                    rssi=rssi.mean(0)[None])

    def calibrate_from_file(self, path):
        rd = FileReader(path)
        eng = Engine.__new__(Engine)
        eng.__dict__.update(dict(links=self.links, lid=self.lid, rounds={}, latest=None, rate_count=[0] * len(self.links),
                                 state={"t": 0}))
        wins = []
        frames = rd.frames()
        while frames:
            for t, p in frames:
                eng.add(t, p)
            frames = rd.frames()
        if eng.latest is None:
            sys.exit(f"no CSI in {path}")
        rounds = sorted(eng.rounds)
        for end in rounds[WIN::WIN // 2]:
            w = eng.window(end)
            if w is not None:
                wins.append(w)
        if len(wins) < 10:
            sys.exit(f"{path}: not enough usable data for a calibration")
        self.ref = reference({k: np.concatenate([w[k] for w in wins]) for k in FEATURE_KEYS})
        self.state["msg"] = f"calibrated from {os.path.basename(path)} ({len(wins)} windows)"

    # ---------------------------------------------------------------- update
    def step(self, now_stream):
        """Call every STEP_S of stream time."""
        if self.latest is None:
            return
        end = (self.latest - LAG) & 0xFFFF
        w = self.window(end)
        # forget old rounds
        for r in [r for r in self.rounds if ((self.latest - r) & 0xFFFF) > 4 * WIN]:
            del self.rounds[r]
        if self.rate_t is None:
            self.rate_t = now_stream
        elif now_stream - self.rate_t >= 2:
            dt = now_stream - self.rate_t
            self.state["link_rate"] = [round(c / dt, 1) for c in self.rate_count]
            self.rate_count = [0] * len(self.links)
            self.rate_t = now_stream
        if w is None:
            self.state["mode"] = "waiting for all six links"
            return
        if self.ref is None:
            if self.cal_start is None:
                self.cal_start = now_stream
            self.cal.append(w)
            left = CAL_S - (now_stream - self.cal_start)
            self.state["mode"] = f"CALIBRATING: keep the area empty ({max(0, left):.0f} s)"
            if left <= 0:
                self.ref = reference({k: np.concatenate([x[k] for x in self.cal]) for k in FEATURE_KEYS})
                self.state["msg"] = f"calibrated from the first {CAL_S:.0f} s"
            return
        fx = relative(w, self.ref)
        p_present = float(self.m["present"].predict_proba(fx)[0, 1])
        p_moving = float(self.m["moving"].predict_proba(fx)[0, 1])
        pc = np.zeros(9)
        if "where_moving" in self.m and p_moving > 0.5:
            wm = self.m["where_moving"]
            pc[wm.classes_] = wm.predict_proba(fx[:, self.m["motion_cols"]])[0]
        else:
            pc[self.m["where"].classes_] = self.m["where"].predict_proba(fx)[0]
        v = np.concatenate([[p_present, p_moving], pc])
        self.ema = v if self.ema is None else (1 - EMA_NEW) * self.ema + EMA_NEW * v
        p_present, p_moving = float(self.ema[0]), float(self.ema[1])
        rule = self.m.get("movement_rule")
        if rule is None:
            pc = self.ema[2:]
        else:
            # Movement rule: between updates a person stays put or steps to a touching cell
            # (never jumps across the room), and does not vanish while still present.
            if p_present < 0.5 or self.belief is None or now_stream - self.belief_t > rule["gap_s"]:
                self.belief = np.full(9, 1 / 9)
            stay = rule["stay_walk"] if p_moving > 0.5 else rule["stay_still"]
            stay = stay ** (STEP_S / rule["hop_s"])          # rule was tuned on 0.5 s steps
            A = np.where(self.adj == 0, stay, 0.0)
            A += np.where(self.adj == 1, (1 - stay) / self.adj_n[:, None], 0.0)
            b = (self.belief @ A) * (pc + 1e-3)
            self.belief = b / b.sum()
            self.belief_t = now_stream
            pc = self.belief
        xy = np.array([self.geo["cell_xy"][c] for c in self.cells])
        wgt = pc ** 2                                   # sharpen: the dot follows the likeliest cells
        est = (wgt / wgt.sum()) @ xy if p_present > 0.5 and wgt.sum() > 0 else None
        self.state.update(mode="LIVE", present=p_present, moving=p_moving, probs=[float(x) for x in pc],
                          est=None if est is None else [float(est[0]), float(est[1])])


PAGE = r"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>WiFi CSI live map</title>
<style>
:root{--bg:#0f1115;--fg:#e8e8e8;--dim:#8a8f98;--card:#181b22}
html,body{margin:0;background:var(--bg);color:var(--fg);font-family:system-ui,sans-serif}
#wrap{display:flex;flex-wrap:wrap;gap:16px;padding:16px;align-items:flex-start}
canvas{background:#0b0d10;border-radius:10px;max-width:100%}
#side{min-width:260px;flex:1}
.card{background:var(--card);border-radius:10px;padding:14px 16px;margin-bottom:12px}
.big{font-size:30px;font-weight:700}.lbl{color:var(--dim);font-size:13px;text-transform:uppercase;letter-spacing:.05em}
.bar{height:10px;background:#2a2f3a;border-radius:5px;overflow:hidden;margin-top:6px}.bar>div{height:100%;background:#4f9cf7}
#mode{font-size:14px;color:#f0c674}#msg{font-size:12px;color:var(--dim);margin-top:4px}
table{font-size:13px;color:var(--dim);border-collapse:collapse}td{padding:2px 8px 2px 0}
</style></head><body><div id="wrap"><canvas id="c" width="__CW__" height="__CH__"></canvas><div id="side">
<div class="card"><div id="mode">connecting...</div><div id="msg"></div></div>
<div class="card"><div class="lbl">Person present</div><div class="big" id="pres">-</div><div class="bar"><div id="presb" style="width:0"></div></div></div>
<div class="card"><div class="lbl">Activity</div><div class="big" id="mov">-</div><div class="bar"><div id="movb" style="width:0"></div></div></div>
<div class="card"><div class="lbl">Most likely cell</div><div class="big" id="cell">-</div><div id="truth" style="color:#9ad;margin-top:4px"></div></div>
<div class="card"><div class="lbl">Records per second per link</div><table id="links"></table></div>
</div></div>
<script>
const GEO=__GEO__;
const W=GEO.W,H=GEO.H,c=document.getElementById('c'),g=c.getContext('2d');
const cells=['A1','B1','C1','A2','B2','C2','A3','B3','C3'];
const pad=40,sx=(c.width-2*pad)/W,sy=(c.height-2*pad)/H;
const X=x=>pad+x*sx,Y=y=>pad+y*sy;
const cxy=n=>GEO.cell_xy[n];
const nodes=GEO.nodes;
// Smooth heat map: each cell's probability is spread as a soft blob around its centre, so the
// map shows one hot spot (deep red) fading out over the floor, with no cell boundaries.
const HW=Math.round(40*W),HH=Math.round(40*H),off=document.createElement('canvas');off.width=HW;off.height=HH;
const og=off.getContext('2d'),img=og.createImageData(HW,HH),SIG=0.45*Math.sqrt(W*H/9);
const STOPS=[[0,[236,232,224]],[0.35,[254,217,118]],[0.6,[253,141,60]],[0.82,[227,26,28]],[1,[128,0,38]]];
function cmap(v){v=Math.max(0,Math.min(1,v));for(let k=1;k<STOPS.length;k++){if(v<=STOPS[k][0]){const [a,ca]=STOPS[k-1],[b,cb]=STOPS[k],f=(v-a)/(b-a);
 return ca.map((x,j)=>Math.round(x+(cb[j]-x)*f));}}return STOPS[STOPS.length-1][1];}
function draw(s){
 g.clearRect(0,0,c.width,c.height);
 const live=s.mode=='LIVE',pres=live?s.present:0,ctr=cells.map(cxy);
 const field=new Float32Array(HW*HH);let mx=1e-9;
 for(let j=0;j<HH;j++)for(let i=0;i<HW;i++){const x=(i+0.5)/HW*W,y=(j+0.5)/HH*H;let v=0;
   for(let k=0;k<9;k++){const dx=x-ctr[k][0],dy=y-ctr[k][1];v+=s.probs[k]*Math.exp(-(dx*dx+dy*dy)/(2*SIG*SIG));}
   field[j*HW+i]=v;if(v>mx)mx=v;}
 const strength=Math.max(0,Math.min(1,(pres-0.3)/0.5));        // fades in as presence rises past 30%
 for(let q=0;q<HW*HH;q++){const col=cmap(strength*Math.pow(field[q]/mx,1.6));img.data[4*q]=col[0];img.data[4*q+1]=col[1];img.data[4*q+2]=col[2];img.data[4*q+3]=255;}
 og.putImageData(img,0,0);g.imageSmoothingEnabled=true;g.drawImage(off,X(0),Y(0),W*sx,H*sy);
 g.strokeStyle='#ffffff88';g.lineWidth=2;g.strokeRect(X(0),Y(0),W*sx,H*sy);
 g.fillStyle='#00000040';g.font='13px system-ui';cells.forEach(n=>{const [x,y]=cxy(n);g.fillText(n,X(x)-8,Y(y)+5);});
 Object.entries(nodes).forEach(([k,[x,y]])=>{g.fillStyle='#2f6fd6';g.fillRect(X(x)-9,Y(y)-9,18,18);g.fillStyle='#fff';g.font='bold 13px system-ui';g.fillText(k,X(x)-4,Y(y)+5);});
 if(s.truth){const [x,y]=cxy(s.truth);g.strokeStyle='#1f8fff';g.lineWidth=4;g.beginPath();g.arc(X(x),Y(y),26,0,7);g.stroke();}
}
async function tick(){try{const s=await (await fetch('/state',{cache:'no-store'})).json();
 document.getElementById('mode').textContent=s.mode+(s.replay?'  (replay '+s.clock+')':'');document.getElementById('msg').textContent=s.msg||'';
 const pr=s.present,mv=s.moving,live=s.mode=='LIVE';
 document.getElementById('pres').textContent=live?(pr>0.5?'YES':'no')+'  '+(100*pr).toFixed(0)+'%':'-';document.getElementById('presb').style.width=(100*pr)+'%';
 document.getElementById('mov').textContent=live&&pr>0.5?(mv>0.5?'moving':'still')+'  '+(100*mv).toFixed(0)+'%':'-';document.getElementById('movb').style.width=(100*mv)+'%';
 const best=s.probs.indexOf(Math.max(...s.probs));document.getElementById('cell').textContent=live&&pr>0.5?cells[best]:'-';
 document.getElementById('truth').textContent=s.truth?'taps say: '+s.truth:(s.replay?'taps say: (no position)':'');
 document.getElementById('links').innerHTML=s.links.map((l,i)=>`<tr><td>${l}</td><td>${s.link_rate[i]}</td></tr>`).join('');
 draw(s);}catch(e){document.getElementById('mode').textContent='no connection to live_map.py';}
 setTimeout(tick,200);}
tick();
</script></body></html>"""


def page(geo):
    """The map page, sized to the site: the longer side gets 640 px plus 40 px margins."""
    k = 640 / max(geo["W"], geo["H"])
    return (PAGE.replace("__GEO__", json.dumps(geo))
                .replace("__CW__", str(round(geo["W"] * k) + 80)).replace("__CH__", str(round(geo["H"] * k) + 80)))


def serve(engine, port, extra):
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path.startswith("/state"):
                st = dict(engine.state)
                st.update(extra)
                st["links"] = [f"N{a}<-N{b}" for a, b in engine.links]
                body = json.dumps(st).encode()
                ctype = "application/json"
            else:
                body, ctype = page(engine.geo).encode(), "text/html; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = http.server.ThreadingHTTPServer(("0.0.0.0", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"Live map: http://localhost:{port}")


def main():
    ap = argparse.ArgumentParser(description="Real-time presence / motion / position map")
    ap.add_argument("--model", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--follow", help="the .bin the logger is writing right now")
    g.add_argument("--replay", help="a finished .bin to play back")
    ap.add_argument("--calib", help="an empty-room .bin to calibrate from (otherwise: first 30 s, area empty)")
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed (1 = real time)")
    ap.add_argument("--port", type=int, default=8770)
    a = ap.parse_args()
    with open(a.model, "rb") as f:
        model = pickle.load(f)
    for k in ("present", "moving", "where", "where_moving"):
        if k in model:
            model[k].n_jobs = 1          # one window at a time: threads only add delay
    eng = Engine(model, a.calib)
    path = a.follow or a.replay
    truth = Truth(path[:-4] + "_events.csv") if a.replay else None
    extra = {"replay": bool(a.replay), "clock": ""}
    serve(eng, a.port, extra)
    rd = FileReader(path)
    next_step = None
    t_wall0 = t_str0 = None
    pending = collections.deque()
    try:
        while True:
            pending.extend(rd.frames())
            if a.follow and not pending:
                time.sleep(0.05)
                continue
            if a.replay and not pending:
                print("replay finished")
                time.sleep(3600)
            # pace replays to real time; in follow mode just consume what is there
            now = time.time()
            while pending:
                t, p = pending[0]
                if a.replay:
                    if t_wall0 is None:
                        t_wall0, t_str0 = now, t
                    if (t - t_str0) / a.speed > now - t_wall0:
                        break
                pending.popleft()
                eng.add(t, p)
                if next_step is None:
                    next_step = t + STEP_S
                while t >= next_step:
                    eng.step(next_step)
                    if truth:
                        eng.state["truth"] = truth.at(next_step)
                        extra["clock"] = time.strftime("%H:%M:%S", time.localtime(next_step))
                    next_step += STEP_S
            time.sleep(0.02)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
