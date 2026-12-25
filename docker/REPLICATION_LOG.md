---
venue: IROS
year: 2024
repo: zengwz__FusionTrack
url: https://github.com/zengwz/FusionTrack
commit: 492e35a
paper: "FusionTrack: An Online 3D Multi-object Tracking Framework Based on Camera-LiDAR Fusion"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/fetch_data.sh, docker/prepare_data.py, docker/run_tracker.py, docker/check_result.py, docker/run_demo.sh
base_image: python:3.10-slim-bookworm
gpu_required: "no"
data: "downloaded, 105 MB: authors' PointGNN/RRC detections and appearance features (Google Drive), KITTI tracking labels, calibration and GPS/IMU (public S3 files); no images or point clouds needed"
demo: tracks the 11 KITTI validation sequences (cars) with the authors' configuration and detections, evaluates with the repository's evaluator and with unmodified TrackEval
run_command: "docker build -t osrr/zengwz__fusiontrack:demo . && docker/fetch_data.sh <data> && docker run --rm --user $(id -u):$(id -g) -v <data>:/data -v <out>:/out osrr/zengwz__fusiontrack:demo"
result: partial
result_detail: "KITTI val, 11 sequences, car: HOTA 84.10, MOTA 94.14, IDF1 96.66, 7 ID switches; all 21 training sequences: HOTA 81.314 / MOTA 90.403, equal to a third party's published run (81.313 / 90.403); EagerMOT on the same 3D detections and val sequences: HOTA 79.08, or 80.30 without its tracks of low confidence, so +5.0 or +3.8 here vs +4.11 on the test server in the paper. The paper's 78.50 % HOTA is a KITTI test-server result (not repeatable) and its validation tables are not publicly readable"
fixes: "tracker.format_convert(config) raises TypeError (bridged at run time); the command of the readme is rejected (positional argument) and --cfg_file is refused by the evaluator (bridged); pose files computed from KITTI GPS/IMU; empty point-cloud files because the code only counts them; evaluator sequence lists written; folder 'tesing' of the data archive renamed to 'testing'; numpy pinned to 1.23.5; one BLAS thread (5 times faster on 2 CPUs)"
image_size: 572 MB
build_minutes: 1
work_minutes: 30
date: "2026-12-24"
---

## Summary

FusionTrack runs on the authors' detections and gives **HOTA 84.10, MOTA 94.14, 7 ID switches** for cars on the 11 KITTI validation sequences. On all 21 training sequences it gives the same numbers as a run that another user published in a fork (HOTA 81.314 vs 81.313, MOTA 90.403 in both).

The result is `partial` because our numbers cannot be compared with the paper's tables. The only number of the paper that is publicly readable is in the abstract: 78.50 % HOTA, 4.11 points above EagerMOT with the same detectors. It is a KITTI test-server result (EagerMOT's test value is 74.39 %), and the server needs an account and an upload. As a substitute, EagerMOT was run on the same 3D detections and validation sequences: FusionTrack is 3.8 HOTA points better when the low-confidence boxes of EagerMOT are removed (5.0 with all its boxes).

## Repository

Pure Python tracker: a Kalman filter (constant acceleration) with 3D GIoU matching, plus three modules: detections without a 2D box are dropped (fewer false positives), lost detections are matched by appearance (fewer ID switches), and unmatched tracks that have a 2D box are kept (fewer misses). One commit, no other branch. `evaluation_HOTA/` is a copy of TrackEval. No licence file.

Issues: #1 (closed) asks for the paper; #2 (open) asks where the pose files come from. The author points there to issue 17 of 3D-Multi-Object-Tracker (PC3T), where the poses are said to come from the KITTI GPS/IMU files with the official tools.

## Steps

1. **Paper.** Closed access; Semantic Scholar and OpenAlex list no open copy, the IEEE page gave no text. Two arXiv papers that cite it (2603.08199, 2602.13772) do not repeat its numbers. The KITTI leaderboard page of 2026-12-24 shows no entry named FusionTrack or with 78.50 %.
2. **Pass criterion, written before the first run and not changed:**
   - C1: the repository's evaluator and unmodified TrackEval (12c8791) agree within 0.001.
   - C2: val MOTA >= 91.5 (EagerMOT paper, Table V, same detectors: 92.5; 1.0 tolerance).
   - C3: val HOTA >= 78.50 (the paper's test value; a different set, so only a lower bound).
   - C4: all 21 training sequences within 0.5 HOTA and 0.5 MOTA of `eval.txt` in the fork `nuclearslippers/FusionTrack_exp` (81.313 / 90.403). This fork changes only the paths, the sequence list and the call that crashes.
   - Even with PASS, at most `partial` without the paper's validation numbers.
3. **Poses.** `prepare_data.py` computes them with the formula of the KITTI devkit. They agree with the pose files that the PC3T authors publish for all 50 sequences (largest position difference 0.0001 m). They are in the GPS/IMU frame, while the boxes are in the LiDAR frame. This is also the convention of PC3T, so it was kept.
4. **Point clouds.** The code lists the `velodyne` folder to count the frames and never opens a file. Empty files are enough. The file list of the real 36.8 GB archive (read with range requests, 2 MB) shows 443 files for sequence 0001 (177-180 missing) and complete sequences elsewhere; the empty files copy this.
5. **Authors' code untouched, with the data in place:**
   - The command of the readme: `kitti_3DMOT.py: error: unrecognized arguments: config/fusion_mot.yaml` (the script only knows `--cfg_file`).
   - Without arguments: `TypeError: Tracker3D.format_convert() takes 1 positional argument but 2 were given` after the first sequence (`kitti_3DMOT.py:105`, `tracker/tracker.py`).
   - With `--cfg_file config/fusion_mot.yaml` (and the TypeError fixed): all sequences are tracked, then `error: unrecognized arguments: --cfg_file config/fusion_mot.yaml`, because `eval_kitti()` parses the command line again.
   - Smallest fix, tested on a copy: `tracker.format_convert()` without the argument; then `python3 kitti_3DMOT.py` works. For the command of the readme, two more lines: `parser.add_argument('cfg_file', nargs='?', default=...)` in `kitti_3DMOT.py` and `parser.parse_known_args()[0].__dict__` in `evaluation_HOTA/scripts/run_kitti.py`. In both cases the 11 track files are identical to those of our runner (HOTA 84.104, MOTA 94.140).
   - `docker/run_tracker.py` bridges these without editing the repository.
6. **Speed.** The first run gave 41 FPS, with one BLAS thread 210-226 FPS (2 CPUs, shared host). Same scores.
7. **EagerMOT** was run from our earlier replication (its best KITTI parameters) with blank images of the right size, because it only reads their size. All 10244 PointGNN boxes of FusionTrack on the validation sequences have exactly the size of a box of the same frame in EagerMOT's file set. The 2D boxes are RRC in both, but EagerMOT takes them from the MOTSFusion release, and they were not compared.

## Result

```
sequence          HOTA     DetA     AssA     MOTA     MOTP     IDF1     IDSW   CLR_FP   CLR_FN
COMBINED_SEQ    84.104   82.625   85.909   94.140   88.280   96.662        7      101      383
[demo] ok   evaluators agree, largest difference 0.000000
[demo] ok   MOTA 94.14 >= 91.5
[demo] ok   HOTA 84.10 >= 78.50
[demo] RESULT: PASS
```

C4, all 21 training sequences:

| | HOTA | AssA | MOTA | IDSW | FP | FN |
| --- | --- | --- | --- | --- | --- | --- |
| fork `eval.txt` (third party) | 81.313 | 83.464 | 90.403 | 35 | 284 | 1991 |
| ours | 81.314 | 83.468 | 90.403 | 35 | 284 | 1991 |

Per sequence, MOTA, IDSW, FP and FN are equal in all 21; HOTA differs by at most 0.04.

Comparison with EagerMOT, cars:

| | EagerMOT HOTA | FusionTrack HOTA | difference |
| --- | --- | --- | --- |
| KITTI test server (paper's abstract; EagerMOT paper, Table III) | 74.39 | 78.50 | +4.11 |
| validation, ours, all boxes of EagerMOT | 79.08 | 84.10 | +5.03 |
| validation, ours, EagerMOT boxes with confidence > 0.5 | 80.30 | 84.10 | +3.80 |

Our EagerMOT run has MOTA 88.23; its paper reports 92.5 on validation (Table V). Most of this difference comes from boxes of low confidence. EagerMOT writes all its tracks and lowers the confidence of those without a 2D match; its author says (issue 20 of EagerMOT) that such tracks will probably fall below the evaluation threshold. TrackEval has no such threshold. Without the car boxes of confidence 0.5 or less, MOTA is 91.47 and HOTA 80.30; for every limit that we tried from 0.15 to 1.0, HOTA is between 80.0 and 80.3 and MOTA between 90.9 and 91.5. FusionTrack also drops 3D detections with a score of 0.5 or less (`SF_thres_3d`), so +3.8 is the fairer number. These limits were tried after the first result was known. The last point of MOTA is not explained. One known difference: the EagerMOT paper uses a threshold of 0.6 for the RRC boxes, the released parameters 0.0 (222 of 9767 boxes are not above 0.6); this was not run.

Ablation with configuration changes only (our own settings: the ablation variants of the paper are not in the repository):

| validation, car | HOTA | MOTA | IDSW | FP | FN |
| --- | --- | --- | --- | --- | --- |
| complete | 84.10 | 94.14 | 7 | 101 | 383 |
| no 2D check of detections (`det_filter_thres=-1`) | 82.21 | 90.29 | 7 | 466 | 341 |
| no recovery of tracks (`tra_recover_thres=2`) | 82.42 | 92.37 | 6 | 78 | 555 |
| no appearance matching (`feat_thres=-1`) | 83.83 | 93.93 | 26 | 104 | 379 |
| none of the three | 80.55 | 88.33 | 27 | 444 | 507 |
| `cost_input=dist` (3D only) | 80.33 | 87.72 | 27 | 495 | 507 |
| `cost_input=feat` (appearance only) | 76.00 | 85.73 | 80 | 548 | 568 |
| motion model CV / CTRV / CTRA | 83.73 / 84.24 / 84.24 | 94.06 / 94.37 / 94.28 | 6 / 6 / 7 | 100 / 99 / 99 | 392 / 367 / 373 |

Each module reduces the kind of error that the paper assigns to it. The choice of motion model matters little (0.5 HOTA).

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/zengwz__FusionTrack.git
cd zengwz__FusionTrack
docker build -t osrr/zengwz__fusiontrack:demo .
mkdir -p <data> <out>
docker/fetch_data.sh <data>
docker run --rm --user $(id -u):$(id -g) \
  -v <data>:/data -v <out>:/out osrr/zengwz__fusiontrack:demo
```

`<data>` and `<out>` are absolute paths. The demo takes about 40 s. For an ablation, add `bash docker/run_demo.sh --set det_filter_thres=-1` at the end. For the 21 training sequences, add `python3 docker/run_tracker.py --data /data --work /out --split training`.

## Limitations / notes

- **Test server:** the 29 test sequences were tracked (37665 boxes) but cannot be scored; nothing was uploaded.
- **Test folder name:** the archive of the authors calls the 3D test detections `pointgnn/tesing`, the code reads `testing`. A missing detection file counts as "no detections", so the test run ends without an error and with empty result files (sequence 0000: 0 lines, 3460 after renaming). The authors' script with the fixes of step 5 behaves the same: exit code 0, 29 empty files.
- **Last frame:** `KittiTrackingDataset.__len__` is the number of point clouds minus one, so the last frame of each sequence is never tracked (the last five in 0001). With all frames (`len(self.poses)`): HOTA 84.32, MOTA 94.40; the 22 fewer misses are the 22 labelled cars of these frames. The line is the same in PC3T, on which the code is based. We found no reason for it: the detections of these frames exist, the index starts at 0, and the missing point clouds of 0001 are not at the end.
- **A condition that is never true:** in `update_unmatch_tra_by_det2d`, `max(ious_bev[i]) > 0.01` should keep a track from being recovered on top of a detection, but `area_compute` returns negative IoU (a cost), so the test never holds. It was true 0 times for 1434 unmatched tracks; with the sign changed it would be true 31 times, and 16 of the 637 recovered boxes lie on a detection. With the sign changed, HOTA is 84.04 instead of 84.10: no practical effect here.
- **Frames without 3D detections:** the recovery branch in `tracking()` tests `cost_input` where `name_profix` seems intended and is never entered. When it is forced, it fails with `max() arg is an empty sequence`.
- **Detections:** the PointGNN set is named `t3_trainval` in EagerMOT's release. If its training data overlaps the validation sequences, the validation scores are optimistic. Not confirmed.
- **FPS** of the script covers the association only, not detection or file reading.
- **Heading:** written angles are not wrapped to [-pi, pi]. Between runs with a different number of BLAS threads they can differ by 2 pi in a few boxes; this does not affect the 2D scores.
- Containers ran with `--cpus=2`, one at a time; builds only install wheels.
- KITTI data: CC BY-NC-SA 3.0, downloaded by the user, not in the image or the repository.

## Reviewer note (2026-12-24)

The CLEAR-MOT errors were counted again with a separate evaluator (own matching and KITTI filtering, no TrackEval code): FP, FN, ID switches and MOTA are identical
for the complete tracker (101 / 383 / 7, 94.140), the four ablation runs, EagerMOT (701 / 261 / 24, 88.232) and the 21 training sequences (284 / 1991 / 35, 90.403).
Checked in the source: `area_compute` returns the negative overlap, and `KittiTrackingDataset.__len__` is one less than the number of frames.
The criteria file is older than the first scored run (the run before it stopped with the TypeError). The result stays **partial**: the paper's validation tables could not be read, and its headline is a
test-server value.
