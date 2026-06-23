#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RAW_DIR="${SCRIPT_DIR}/../data/raw"

mkdir -p "${RAW_DIR}"

# use light DB for testing
bakta_db download --type light -o "${RAW_DIR}"

# TODO: update for full DB
# bakta_db download --type full -o "${RAW_DIR}"
