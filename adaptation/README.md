# Adaptation package

This directory contains the supplied trained adaptation, dataset, logs and evidence.
See ../README.md for the final submission, scope of results and runtime limitations.
Run the final application from the repository root: `python app.py`.

For research reproduction in a separate copy only, change into this directory.
`prepare.py` reads the original dataset at ../data; `train.py` initializes from
../runs/{n,s}/weights/best.pt. Historical config.json files retain the archive's
original baseline/{n,s}.pt provenance. They were not regenerated or edited.
`benchmark.py path/to/Foto_Nyata_Uji_YOLO26.zip` reads the externally supplied
camera ZIP; raw camera photos remain local. It compares original and adapted
models and overwrites this directory's evidence, so keep the supplied results.

The app.py/index.html copies here are the archive's self-contained application;
the final root application adds workflow instructions and uses config/app.json.
