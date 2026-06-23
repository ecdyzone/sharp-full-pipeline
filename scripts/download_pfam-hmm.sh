#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RAW_DIR="${SCRIPT_DIR}/../data/raw"

URL="https://ftp.ebi.ac.uk/pub/databases/Pfam/current_release/Pfam-A.hmm.gz"
FILE_GZ="${RAW_DIR}/Pfam-A.hmm.gz"
FILE="${RAW_DIR}/Pfam-A.hmm"

mkdir -p "${RAW_DIR}"

wget -O "${FILE_GZ}" "${URL}"

gunzip -c "${FILE_GZ}" >"${FILE}"

rm -f "${FILE_GZ}"
