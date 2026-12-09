# Dataset

The labelled recordings are too large for the repository (about 265 MB for the room alone), so
they are published separately as a release asset / shared folder:

| Site | Sessions | Recordings | Labelled 1 s windows |
|---|---|---|---|
| Corridor (3.0 m x 2.7 m) | 3 | empty, standing, walking per session | 10,643 |
| Room (1.83 m x 3.14 m) | 3 | empty_a, empty_b, stand, sit, walk per session | 9,042 |

Each recording is a `<kind>_<session>.bin` file written by `software/tools/csi_logger_v2.py`,
with a matching `<kind>_<session>_events.csv` holding the phone-tap position labels.

Build the training sets:

    python software/ml/grid_dataset.py room_clean room_clean.npz --site room
    python software/ml/grid_dataset.py grid grid.npz
