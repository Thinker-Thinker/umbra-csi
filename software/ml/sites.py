"""
sites.py: floor geometry for each place the system is set up.

Coordinates are in metres as drawn on the live map: x to the right, y downwards.
Columns A-C and rows 1-3 give the 9 cells; A1 is always the cell next to node 0.
Add a new site here (measure the grid and node corners) and pass --site <name>
to grid_dataset.py. The model then carries the geometry to live_map.py.
"""

SITES = {
    # Corridor bench: 3 m x 2.7 m, node 0 top-left.
    "corridor": dict(
        W=3.0, H=2.7,
        nodes={0: (0.0, 0.0), 2: (3.0, 0.0), 1: (0.0, 2.7), 3: (3.0, 2.7)},
        col_x={"A": 0.5, "B": 1.5, "C": 2.5},
        row_y={1: 0.45, 2: 1.35, 3: 2.25},
    ),
    # Room: grid 1.83 m (N1-N0) x 3.14 m (N1-N2), drawn as in the sketch:
    # N1 top-left, N0 top-right, N2 bottom-left, N3 bottom-right.
    # Column A runs along the N0-N3 side, column C along the N1-N2 side; row 1 is at the N1-N0 end.
    "room": dict(
        W=1.83, H=3.14,
        nodes={1: (0.0, 0.0), 0: (1.83, 0.0), 2: (0.0, 3.14), 3: (1.83, 3.14)},
        col_x={"A": 1.83 * 5 / 6, "B": 1.83 * 3 / 6, "C": 1.83 * 1 / 6},
        row_y={1: 3.14 * 1 / 6, 2: 3.14 * 3 / 6, 3: 3.14 * 5 / 6},
    ),
}

CELLS = [c + str(r) for r in (1, 2, 3) for c in "ABC"]          # A1 B1 C1 A2 ... C3


def get(name):
    if name not in SITES:
        raise SystemExit(f"unknown site {name!r}; choose from {', '.join(SITES)}")
    return SITES[name]


def cell_xy(site, cell):
    s = get(site) if isinstance(site, str) else site
    return s["col_x"][cell[0]], s["row_y"][int(cell[1])]


def geometry(name):
    """Plain dict saved into the dataset and the model, read by live_map.py."""
    s = get(name)
    return dict(site=name, W=s["W"], H=s["H"],
                nodes={int(k): [float(v[0]), float(v[1])] for k, v in s["nodes"].items()},
                cell_xy={c: [float(v) for v in cell_xy(s, c)] for c in CELLS})
