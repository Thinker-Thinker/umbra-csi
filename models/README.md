# Trained models

The trained checkpoints (`.pkl`, about 30-40 MB each) are not committed; they are attached to the
v1.0 release: https://github.com/Thinker-Thinker/umbra-csi/releases/tag/v1.0

| File | Trained with | Used for |
|---|---|---|
| `room_model.pkl` | `software/ml/venue_model.py`, all room sessions + corridor | live map in the room |
| `venue_s23.pkl` | `software/ml/venue_model.py --holdout 1`, room session 1 left out | honest replay of room session 1 (the defence demo) |

Rebuild them from the dataset:

    python software/ml/venue_model.py room_clean.npz grid.npz models/room_model.pkl
    python software/ml/venue_model.py room_clean.npz grid.npz models/venue_s23.pkl --holdout 1

Replay the demo recording:

    python software/ml/live_map.py --model models/venue_s23.pkl --replay data/demo/live_demo.bin
