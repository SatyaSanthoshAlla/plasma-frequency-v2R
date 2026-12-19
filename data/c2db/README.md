# C2DB input data (not included)

The models use two inputs from the Computational 2D Materials Database (C2DB, https://2dhub.org/):

- `index.csv` : one row per material (C2DB UID, formula, properties, plasma frequency targets Px/Py).
- `cif/` : one CIF structure file per material (12,341 files), named `<C2DB UID>.cif`.

Get them from C2DB, put both in one folder, and set `C2DB_ROOT` to that folder.
