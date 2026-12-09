# Firmware bring-up notes (CSI v2)

One firmware for all four sensing nodes (ID chosen from the board's factory MAC),
one for the central, and a binary logger.

## 1. Get each board's factory MAC
    python -m esptool --port COMx read_mac
Put the four MACs into `BOARD_FACTORY_MAC` in `sensing_node/main/main.c` (node 0..3).
A board whose MAC is not in the table prints it every second and refuses to run.
(Bring-up shortcut: set `FORCE_NODE_ID` to 0..3 and flash that board; set it back to -1 afterwards.)

## 2. Build
Two folders, `central/` and `sensing_node/`. In each:

    idf.py set-target esp32       # first time in a NEW folder only (it resets sdkconfig)
    idf.py build

CSI must be enabled (Component config -> Wi-Fi -> "WiFi CSI"). `sdkconfig.defaults` turns it on
for a fresh folder; check with `grep CSI sdkconfig`. If you would rather reuse your existing
project folders, copy only `main.c` and `csi_proto.h` into their `main/` and keep your sdkconfig
(the central no longer needs the 921600 console setting; the baud rate is set in code).
If your `main/CMakeLists.txt` lacks `driver` (central) and `esp_driver_gptimer` (node, for the hardware timer) or `esp_timer` in REQUIRES, add them.

## 3. Flash
Build the node image ONCE, then flash the same image to each board:

    idf.py -p COMa flash
    idf.py -p COMb flash
    ...
Flash the central from the `central/` folder. Label each board with its role and MAC.

## 4. Run
    cd tools
    pip install pyserial numpy
    python csi_logger_v2.py COM5            # the CENTRAL's port

Expected within a few seconds: `central v2 boot ...`, then a live line like
`N0<-1: 50.0/s  N1<-2: 50.0/s  N2<-0: 50.0/s ...  line ~80%`. Six links at 50 Hz each.
Type commands in the same window (Enter to send): `show`, `round 40000`, `relay all`, `rate 3` ...

    python analyze_v2.py csi_v2_<time>.bin     # health + quality report
    python csi_export.py csi_v2_<time>.bin     # -> .npz for training

## 4b. Report schedule (notes from v2.2; the final v2.3 link set is listed in the main README)
* Channel stays 11 (HT40, secondary below): `WIFI_CHANNEL` / `WIFI_SECOND_ABOVE` in `csi_proto.h`.
* One report slot (default 2.0 ms) per relayed record. Slot order maximises the gap between a
  node's own records. Default relay map 0A,08,03,04 (2,1,2,1 records) -> N0 N1 N2 N0 N3 N2
  (N0<-1, N1<-3, N2<-0, N3<-2, N0<-3, N2<-1). Status goes in a tail slot after the records.
  The central rejects a `relay`/`slots`/`round` setting whose records do not fit in the round.

## 5. First things to check (they decide whether the design holds on real hardware)
1. `worst timer lateness` per node (analyze_v2): with the core-1 hardware-timer scheme it should be
   well under ~200 us (the old esp_timer scheme gave 1.2-1.9 ms typical, 2.5-4 ms worst).
2. Per-link loss % and `maxgap`: expect <1-2%.
3. Serial `line %`: expect about 80% in the default 6-link config. Above 100% the central
   counts `q_drop` and the logger prints CENTRAL_Q_DROP. Fix with `round 25000` (40 Hz) or fewer links.
4. `arrival phase` of each link should sit inside its beacon slot (1.1-2.5 ms for node 0 ... 4.1-5.5 for node 3).
5. Reciprocity under motion: `round 40000`, `relay all`, record a short walk, run analyze_v2.
