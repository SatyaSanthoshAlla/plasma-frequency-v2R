# C2DB input data (not included)

The models use two inputs from the Computational 2D Materials Database (C2DB, https://2dhub.org/):

- `index.csv` : one row per material (C2DB UID, formula, properties, plasma frequency targets Px/Py).
- `cif/` : one CIF structure file per material (12,341 files), named `<C2DB UID>.cif`.

Get them from C2DB, put both in one folder, and set `C2DB_ROOT` to that folder.

The models use the 2,771 C2DB materials that have at least one plasma-frequency value (2,770 with a matching CIF),
and the 9,572 materials without one for prediction. `../split_v2R.csv` lists the split of every labelled material by C2DB UID.
