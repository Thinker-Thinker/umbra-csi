# PCB / Gerber files

No custom printed circuit board was fabricated for this project, so there are no Gerber files.

Each node is built from off-the-shelf modules (ESP32 development board, TP4057 charger module,
MT3608 boost module) wired together on veroboard / point-to-point inside a plastic enclosure.
The wiring is fully described by the schematic in `../schematic/` (KiCad, revision "FINAL version",
25 Nov 2026) and the bill of materials in `../BOM.csv`.

A purpose-built sensor PCB (Wi-Fi chip, protected charger, external antenna connector, rigid mount)
is listed as future work in Chapter Five of the report.
