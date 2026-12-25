#!/usr/bin/env bash
# Download what FusionTrack needs into <data>/downloads (about 105 MB in total).
#   docker/fetch_data.sh <data>
# - KITTI tracking labels, calibration and GPS/IMU data: public files of the
#   KITTI authors, licence CC BY-NC-SA 3.0 (non-commercial use only).
# - PointGNN and RRC detections with the appearance features: Google Drive link
#   of the readme.
# Neither the images nor the point clouds are needed.
set -euo pipefail
dir="${1:?usage: fetch_data.sh <data>}/downloads"
mkdir -p "$dir"
cd "$dir"

get() {  # get <url> <file> <sha256>
  if [ -f "$2" ] && echo "$3  $2" | sha256sum --check --status; then
    echo "[fetch] $2 is already there"
    return
  fi
  curl -fL --retry 8 --retry-delay 5 --retry-connrefused -o "$2.part" "$1"
  echo "$3  $2.part" | sha256sum --check --quiet
  mv "$2.part" "$2"
  echo "[fetch] $2"
}

kitti=https://s3.eu-central-1.amazonaws.com/avg-kitti
get "$kitti/data_tracking_label_2.zip" data_tracking_label_2.zip 6ad1fa0125e3cddcbe4d182e41cd12a854a11b0c733b26c706595f6db5c254e0
get "$kitti/data_tracking_calib.zip" data_tracking_calib.zip 281b8824e82a0710685d0ab641d3f243cffb7af05aebfda550ecfa225742c463
get "$kitti/data_tracking_oxts.zip" data_tracking_oxts.zip 0b93e47a01d9479b7aeffcad50c0a08566f723119b6dfb7a11da3466acaf02de
get "https://drive.usercontent.google.com/download?id=1OoW3NupwGpPaXN1ajs9ObhouLxeTMFfv&export=download&confirm=t" data.zip f4f6eba61c5864249a7e29510b39dca4bb211b2db21ae1386768a4b3bae76a1d
