#!/usr/bin/env bash
# Download the Kaggle PaySim data (ealaxi/paysim1, ~470 MB unzipped) into data/raw/.
#
# Credentials are read by the Kaggle CLI itself from KAGGLE_USERNAME / KAGGLE_KEY
# or from ~/.kaggle/kaggle.json. This script never prints, copies or stores them.
# The data is not redistributed: data/ is git-ignored.
set -euo pipefail
RAW_DIR="${1:-data/raw}"
mkdir -p "$RAW_DIR"
# An empty token variable (secret not set) must not shadow USERNAME/KEY.
if [ -z "${KAGGLE_API_TOKEN:-}" ]; then unset KAGGLE_API_TOKEN; fi
kaggle datasets download -d ealaxi/paysim1 -p "$RAW_DIR" --unzip
# build_features prefers this real file over a simulated one in the same folder
ls -lh "$RAW_DIR"
