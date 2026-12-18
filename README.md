# Umbra

**Device-free human sensing with ESP32 Wi-Fi CSI.** Umbra detects, classifies and locates a person
from the radio shadow they cast, with no camera and nothing worn.

Project title: *Passive Human Localisation and Activity Recognition Using Wi-Fi Channel State
Information on Commodity Hardware*

Final-year project, **Department of Electrical and Electronic Engineering, Faculty of Technology,
University of Ibadan** (2026).
Author: JOKOMBA, Quyum Adeola (231434) · Supervisor: Prof. I. A. Kamil

Four battery-powered ESP32 boards measure how a person disturbs the Wi-Fi signals between them.
A laptop turns those measurements into a live map that shows **whether someone is in the area,
whether they are moving or still, and where they are**, with no camera and nothing worn.
Every session is recorded, so it can be replayed later to reconstruct what happened.
Total hardware cost: about **₦135,000**.

![System architecture and the 20 ms measurement round](docs/figures/fig3_1_architecture.png)

---

## How it works

1. **Radio physics.** A body (mostly water) absorbs and reflects 2.4 GHz signals. When a person
   stands in or walks through the area, the channel between two radios changes. Channel State
   Information (CSI) records that change on each of 118 subcarriers.
2. **Sensing network.** Four sensing nodes (N0–N3) stand at the corners of the area, about 1 m high.
   They transmit to each other with ESP-NOW on Wi-Fi channel 11 (HT40). Six links are measured:
   N0←N2, N0←N3, N1←N0, N1←N3, N2←N1, N3←N2.
3. **Time-slotted round (20 ms).** The central ESP32 starts every round with a SYNC message. Each
   node then transmits a beacon in its own 1 ms slot (the others capture its CSI), and each relays
   its captures to the central in its own 2 ms report slot. Every link is measured 50 times per
   second with no collisions and no clock drift.

   | Time in round (ms) | Activity |
   |---|---|
   | 0–1 | SYNC from the central |
   | 1–5 | Beacons from N0, N1, N2, N3 (1 ms each) |
   | 5–6 | Guard |
   | 6–18 | Six report slots of 2 ms (one 236-byte CSI record each) |
   | 18–19.2 | Status |
   | 19.2–20 | Guard |

4. **Logging.** The central forwards everything to the laptop over USB at 921,600 baud. The logger
   writes a lossless `.bin` file plus an events file (phone-tap position labels, health messages).
5. **Features.** Every 0.2 s the last 1 s of data becomes 204 features (channel shape, motion and
   signal level on each link), all measured **relative to an empty-room reference** recorded at start-up.
6. **Models.** A support vector machine decides whether anyone is present, a random forest decides
   walking or still, and random forests place the person in one of 9 floor cells. A movement filter
   (hidden Markov model) only lets a person stay put or step to a touching cell.
7. **Live map.** A browser page draws the floor plan, the nodes and a heat map of where the person is,
   with presence, activity and the record rate of every link.

![Processing pipeline](docs/figures/d5_pipeline.png)

## Results (always tested on recording sessions the model never saw)

| Task | Corridor | Room |
|---|---|---|
| Walking vs standing still | 95–98% | 94.8–97.3% |
| Walking person, median position error | 0.65 m | 0.79 m |
| Guessing the centre (baseline) | 1.03 m | 1.05 m |
| Anyone present (best model, CNN-LSTM) | 84.7% | 86.7% |
| Still person, 9 cells (chance 11.1%) | – | 48.1% |

Replaying an unseen room session through the live map: walking detected 91% of the time,
cell right or touching 88%. Full results and analysis are in the report (`docs/`).

![Live map replaying an unseen session](docs/figures/fig4_8_replay_pair.png)

---

## Submission contents (Department of EEE, University of Ibadan)

| Required item | Where it is |
|---|---|
| Schematic diagrams | `hardware/schematic/schematic.pdf` and `schematic.png` (KiCad, revision "FINAL version") |
| Gerber or similar files for PCB production | No custom PCB was made; see `hardware/pcb/README.md`. Nodes are wired from off-the-shelf modules as drawn in the schematic |
| Program code | `firmware/` (ESP-IDF, sensing nodes and central) and `software/` (logger, tools, models, live map) |
| 3D design files | No 3D-printed parts; see `hardware/enclosure/README.md` (off-the-shelf ABS boxes) |
| Bill of materials and cost estimate | `hardware/BOM.csv` and `hardware/COST_ESTIMATE.md` |
| Explanation of how the system works | This README (below) and the report in `docs/` |
| Trained models and datasets | Assets of the [v1.0 release](https://github.com/Thinker-Thinker/umbra-csi/releases/tag/v1.0) |

## Repository layout

| Folder | Contents |
|---|---|
| `firmware/sensing_node/` | ESP-IDF 5.3.1 project for the four sensing nodes (one image for all; ID from the board's MAC) |
| `firmware/central/` | ESP-IDF 5.3.1 project for the central (SYNC, relay, USB serial) |
| `firmware/BRINGUP_NOTES.md` | Detailed build, flash and first-run checks |
| `software/tools/` | Logger with phone tap pad, frame decoder, link-quality analysis, alignment, merge and cut tools |
| `software/ml/` | Dataset builder, models, experiments, live-system trainer and the live heat map |
| `hardware/schematic/` | Final KiCad schematic (PDF and PNG) |
| `hardware/BOM.csv`, `hardware/COST_ESTIMATE.md` | Bill of materials and itemised cost estimate |
| `hardware/pcb/`, `hardware/enclosure/` | Why there are no Gerber or 3D files (off-the-shelf modules and boxes) |
| `docs/` | Project report (Word), defence slides, figures |
| `data/` | How to obtain and build the dataset |

## Hardware

Each sensing node: ESP32 development board, one 18650 cell, TP4057 charger, MT3608 boost converter
(5 V into VIN), Schottky diode on the charging input, switch, 470 µF bulk capacitor and status LEDs,
in a **plastic** box (metal would block the signal). The central is a USB-powered ESP32 beside the laptop.
See `hardware/schematic/schematic.pdf` and `hardware/BOM.csv`.

**Placement rule:** keep every link at least one first-Fresnel radius, r₁ = ½√(λL) (about 0.3 m
for a 3 m link), away from walls and metal. A link running along a wall partly cancels itself.

## Quick start

### 1. Firmware (ESP-IDF 5.3.1)
```
cd firmware/sensing_node   # then the same in firmware/central
idf.py set-target esp32
idf.py build
idf.py -p COMx flash
```
Put the four nodes' factory MAC addresses in `BOARD_FACTORY_MAC` in `sensing_node/main/main.c`
first (`python -m esptool --port COMx read_mac`). The channel is set at compile time
(`WIFI_CHANNEL` in `csi_proto.h`). Details: `firmware/BRINGUP_NOTES.md`.

### 2. Laptop software (Python 3.10+)
```
pip install -r software/requirements.txt
python software/tools/csi_logger_v2.py COM5 --out session1     # the central's port
```
Expect six links near 50 records per second.

### 3. Build a dataset and train
```
python software/ml/grid_dataset.py room_clean room_clean.npz --site room
python software/ml/grid_dataset.py grid grid.npz
python software/ml/venue_model.py room_clean.npz grid.npz venue_model.pkl
```

### 4. Live map
```
python software/ml/live_map.py --model venue_model.pkl --follow session1.bin
```
Open http://localhost:8770. Keep the area **empty for the first 30 s** (calibration). Let the nodes
warm up for 10–15 minutes first; an empty-room reference recorded earlier drifts and should not be reused.

### 5. Replay a recording (incident reconstruction)
```
python software/ml/live_map.py --model venue_model.pkl --replay walk_1.bin --calib empty_a1.bin
```
The blue ring shows where the phone taps said the person was; the red spot is the prediction.

## Limitations

One person at a time; a still person is located only roughly; the empty-room reference must be
fresh; batteries last 2–4 hours; channel 11 is shared with other Wi-Fi traffic.

## Report

The full report, with the design calculations, propagation analysis and every result, is in
`docs/Jokomba_231434_Project_Report.docx`.
