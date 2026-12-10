most of this imported folder belongs to mano (hand mesh estimation from skeleton MPII)

## MANO model files (not in the repository)

The MANO hand model files are not tracked, because the MANO licence
(`model/mano_v1_2/models/LICENSE.txt`) forbids making them available to third
parties. Download MANO v1.2 yourself from the official MANO website
(https://mano.is.tue.mpg.de), under its licence, and place the files at the
paths `config.py` expects:

- `model/mano_v1_2/models/MANO_LEFT.pkl` and `model/mano_v1_2/models/MANO_RIGHT.pkl`
  (`OFFICIAL_MANO_PATH`);
- `model/hand_mesh/hand_mesh_model.pkl` (`HAND_MESH_MODEL_PATH`), the MANO
  model converted for `HandMesh` (see `hand_mesh.py`).
