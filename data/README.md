# Dataset

The labelled recordings are too large for the repository (about 265 MB for the room alone), so
they are published as assets of the v1.0 release:
https://github.com/Thinker-Thinker/umbra-csi/releases/tag/v1.0

- `umbra-csi-dataset-corridor.zip` (373 MB)
- `umbra-csi-dataset-room.zip` (265 MB)

Each zip holds the recordings, a `manifest.csv` (session, class, duration, taps and labelled windows
per file) and a `README.txt`. Unzip them into this folder as `data/corridor/` and `data/room/`:

| Site | Sessions | Recordings | Labelled 1 s windows |
|---|---|---|---|
| Corridor (3.0 m x 2.7 m) | 3 | empty_a, empty_b, stand, sit, walk per session | 10,643 |
| Room (1.83 m x 3.14 m) | 3 | empty_a, empty_b, stand, sit, walk per session | 9,042 |

Each recording is a `<kind>_<session>.bin` file written by `software/tools/csi_logger_v2.py`,
with a matching `<kind>_<session>_events.csv` holding the phone-tap position labels.

Build the training sets:

    python software/ml/grid_dataset.py data/room room_clean.npz --site room
    python software/ml/grid_dataset.py data/corridor grid.npz

`data/demo/live_demo.bin` (with its events file) is the room recording replayed in the defence
demonstration. The `.bin`, `_events.csv`, `.npz` and `.zip` files are listed in `.gitignore`, so
local copies here are never committed.
