# Project Cost Estimate

**Project:** Passive Human Localisation and Activity Recognition Using Wi-Fi Channel State Information on Commodity Hardware (Umbra)
**Student:** JOKOMBA, Quyum Adeola (231434) · **Supervisor:** Prof. I. A. Kamil

## Table A: Cost of the system as built

| S/N | Item | Quantity | Unit cost (₦) | Total (₦) |
|---|---|---|---|---|
| 1 | ESP32 development board (four sensing nodes and the central) | 5 | 15,000 | 75,000 |
| 2 | Power and packaging set for the four sensing nodes: 18650 cells, TP4057 charger modules, MT3608 boost converters, 5 V barrel jacks, Schottky diodes, slide switches, capacitors, LEDs, resistors, plastic (ABS) boxes, USB cable | 1 set | 60,000 | 60,000 |
| 3 | Software (ESP-IDF, Python, NumPy, scikit-learn, PyTorch) | – | 0 | 0 |
| | **Total** | | | **135,000** |

The laptop that runs the software was already owned and is not counted. Each battery-powered sensing node costs about ₦30,000 (₦15,000 board + about ₦15,000 power and packaging), and the USB-powered central ₦15,000. A larger area is covered by adding nodes at about ₦30,000 each.

## Table B: Itemised parts for four sensing nodes (reference prices)

| S/N | Item | Qty | Unit price (₦) | Total (₦) | Price source |
|---|---|---|---|---|---|
| 1 | 18650 Li-ion cell, 3.7 V, 2000 mAh | 4 | 2,500 | 10,000 | Checked: Hub360 online shop, 18 Dec 2026 |
| 2 | TP4057 charger module | 4 | 500 | 2,000 | Checked for TP4056 with protection (close substitute), Hub360, 18 Dec 2026; TP4057 itself not checked |
| 3 | MT3608 DC-DC boost module (set to 5 V) | 4 | 1,200 | 4,800 | Checked: Hub360 online shop, 18 Dec 2026 |
| 4 | 5 V barrel jack | 4 | 300 | 1,200 | Estimate, not checked |
| 5 | Schottky diode (e.g. 1N5819) | 4 | 50 | 200 | Estimate, not checked |
| 6 | Slide switch | 4 | 100 | 400 | Estimate, not checked |
| 7 | 470 µF electrolytic capacitor | 4 | 100 | 400 | Estimate, not checked |
| 8 | 100 µF + 100 nF capacitors | 4 pairs | 200 | 800 | Estimate, not checked |
| 9 | LEDs with 1 kΩ resistors | 12 | 50 | 600 | Estimate, not checked |
| 10 | Plastic (ABS) junction box | 4 | 2,500 | 10,000 | Estimate, not checked |
| 11 | USB cable (central to laptop) | 1 | 1,500 | 1,500 | Estimate, not checked |
| 12 | Veroboard, hook-up wire, solder | 1 lot | 3,000 | 3,000 | Estimate, not checked |
| | **Subtotal** | | | **34,900** | |

For comparison, a 38-pin ESP32 development board was listed at ₦20,000 on Jumia on 18 Dec 2026, against the ₦15,000 paid per board.
