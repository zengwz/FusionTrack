# FusionTrack (IROS 2024): online 3D multi-object tracking on KITTI, CPU only.
#
#   docker build -t fusiontrack:demo .
#   docker/fetch_data.sh <data>       # 105 MB: KITTI labels/calib/oxts + detections
#   docker run --rm --user "$(id -u):$(id -g)" -v <data>:/data -v <out>:/out fusiontrack:demo
#
# <data> and <out> are absolute paths of existing folders. The first run arranges
# the data; the tracks and the evaluation go to <out>. See docker/run_demo.sh.
FROM python:3.10-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/matplotlib
# With more BLAS threads than CPUs the tracker was 5 times slower (tiny matrices).
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# numpy < 1.24: the code uses np.mat, np.stack on a generator and (TrackEval) np.float.
RUN pip install --no-cache-dir \
      numpy==1.23.5 scipy==1.10.1 shapely==2.0.6 lap==0.5.12 easydict==1.13 \
      PyYAML==6.0.2 tqdm==4.67.1 matplotlib==3.7.5 opencv-python-headless==4.8.1.78

# Unmodified TrackEval, only to check the copy inside the repository.
ADD https://github.com/JonathonLuiten/TrackEval/archive/12c8791b303e0a0b50f753af204249e622d0281a.tar.gz /opt/trackeval.tar.gz
RUN mkdir /opt/TrackEval \
 && tar -xzf /opt/trackeval.tar.gz -C /opt/TrackEval --strip-components=1 \
 && rm /opt/trackeval.tar.gz

WORKDIR /opt/FusionTrack
COPY . .

RUN useradd --create-home demo && mkdir -p /data /out && chown demo:demo /data /out
USER demo
CMD ["bash", "docker/run_demo.sh"]
