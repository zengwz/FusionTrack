#!/usr/bin/env python3
"""Arrange the downloads in the folder layout that kitti_3DMOT.py reads.

    python3 prepare_data.py <data>     (reads <data>/downloads, see fetch_data.sh)

Three things are not in the downloads and are made here:

* pose/<seq>/pose.txt: computed from the KITTI GPS/IMU files with the formula of
  the KITTI devkit (convertOxtsToPose), the origin that the authors point to in
  issue 2 of the repository. One line per frame, 3x4 matrix, relative to frame 0.
* velodyne/<seq>/*.bin: EMPTY files. The code only counts them to know the number
  of frames; it never opens them with its default options. The real data set has
  no point cloud for frames 177-180 of training sequence 0001, so these four
  files are left out here too.
* evaluate_tracking.seqmap.*: the lists of sequences that TrackEval needs.
"""
import argparse
import pathlib
import shutil
import zipfile

import numpy as np

VAL = [1, 6, 8, 10, 12, 13, 14, 15, 16, 18, 19]  # tracking_seqs_val of the config
MISSING_VELODYNE = {("training", "0001"): {177, 178, 179, 180}}
EARTH_RADIUS = 6378137.0


def oxts_to_poses(oxts):
    """KITTI devkit: Mercator position and roll/pitch/yaw, relative to frame 0."""
    lat, lon, alt, roll, pitch, yaw = oxts[:, :6].T
    scale = np.cos(np.radians(lat[0]))
    poses = np.tile(np.eye(4), (len(oxts), 1, 1))
    poses[:, 0, 3] = scale * np.radians(lon) * EARTH_RADIUS
    poses[:, 1, 3] = scale * EARTH_RADIUS * np.log(np.tan(np.pi * (90 + lat) / 360))
    poses[:, 2, 3] = alt
    for i in range(len(oxts)):
        cr, sr = np.cos(roll[i]), np.sin(roll[i])
        cp, sp = np.cos(pitch[i]), np.sin(pitch[i])
        cy, sy = np.cos(yaw[i]), np.sin(yaw[i])
        rot_x = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        rot_y = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        rot_z = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        poses[i, :3, :3] = rot_z @ rot_y @ rot_x
    return np.linalg.inv(poses[0]) @ poses


def unzip(archive, target):
    with zipfile.ZipFile(archive) as handle:
        handle.extractall(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data", type=pathlib.Path)
    root = parser.parse_args().data
    downloads = root / "downloads"
    kitti = root / "kitti_tracking"
    for name in ("label_2", "calib", "oxts"):
        unzip(downloads / f"data_tracking_{name}.zip", kitti)
    unzip(downloads / "data.zip", root)
    # The archive spells the test folder of the 3D detections "tesing".
    typo = root / "3d_detections/pointgnn/tesing"
    fixed = typo.with_name("testing")
    if typo.is_dir() and not fixed.exists():
        typo.rename(fixed)

    lengths = {}
    for split in ("training", "testing"):
        for oxts_file in sorted((kitti / split / "oxts").glob("*.txt")):
            seq = oxts_file.stem
            poses = oxts_to_poses(np.loadtxt(oxts_file, ndmin=2))
            lengths[split, seq] = len(poses)
            pose_dir = kitti / split / "pose" / seq
            pose_dir.mkdir(parents=True, exist_ok=True)
            np.savetxt(pose_dir / "pose.txt", poses[:, :3].reshape(len(poses), 12), fmt="%.9e")
            velo_dir = kitti / split / "velodyne" / seq
            velo_dir.mkdir(parents=True, exist_ok=True)
            for frame in set(range(len(poses))) - MISSING_VELODYNE.get((split, seq), set()):
                (velo_dir / f"{frame:06d}.bin").touch()

    gt_dir = root / "gt"
    (gt_dir / "label_02").mkdir(parents=True, exist_ok=True)
    for label in (kitti / "training/label_02").glob("*.txt"):
        shutil.copy(label, gt_dir / "label_02")
    for name, seqs in (("val", VAL), ("training", range(21))):
        with open(gt_dir / f"evaluate_tracking.seqmap.{name}", "w", encoding="ascii") as out:
            for seq in seqs:
                out.write(f"{seq:04d} empty 000000 {lengths['training', f'{seq:04d}']:06d}\n")
    print(f"[prepare] {len(lengths)} sequences, {sum(lengths.values())} frames ready in {root}")


if __name__ == "__main__":
    main()
