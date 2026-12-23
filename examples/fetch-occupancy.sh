#!/bin/sh
# Download the UCI Occupancy Detection data into examples/data.
# Needs curl, unzip and sha256sum.
set -eu

url=https://archive.ics.uci.edu/static/public/357/occupancy+detection.zip
expected=4ae3f46aa98eedff564a9f6924d1635173e2fd2c816004342a9be93076d3a81a

cd "$(dirname "$0")"
mkdir -p data
archive=data/occupancy.zip

curl --fail --silent --show-error --location --output "$archive" "$url"
if ! echo "$expected  $archive" | sha256sum --check --status; then
  rm -f "$archive"
  echo "The download doesn't match the expected checksum, so it was removed." >&2
  exit 1
fi

unzip -o -q "$archive" datatraining.txt datatest.txt datatest2.txt -d data
rm "$archive"
echo "Saved the data in $(pwd)/data"
