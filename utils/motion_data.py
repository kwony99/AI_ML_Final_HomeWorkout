"""기말 프로젝트(홈트 동작 분류) 공통 데이터 함수.

영상 하나의 npz(p1_local_extract.py 결과) -> 깨끗한 30fps 관절 시퀀스 -> 30프레임 창.

전처리 3단계 (각 단계가 푸는 문제)
  1) 빠진 프레임 채우기: 사람을 못 잡은 프레임이 0.5초 이하로 비면 앞뒤 좌표를 직선으로 이어 채운다.
     0.5초보다 길게 비면 그 자리에서 영상을 둘로 나눈다. 교수님 p2처럼 그냥 이어 붙이면
     시간이 끊긴 창이 생기기 때문이다.
  2) 30fps로 맞추기: 프레임마다 저장한 영상 속 시각(t_ms)을 기준으로 1/30초 간격 시각의 좌표를
     직선 보간으로 구한다. 폰 영상은 프레임 간격이 18~45ms로 흔들리고, 과제 3 영상은 24fps라서
     그대로 30프레임을 자르면 창마다 담긴 시간이 달라진다.
  3) 앞뒤 정지 구간 자르기: 관절 평균 속도(0.5초 평균)가 0.04 m/s를 넘는 상태가 0.5초 이상 이어지는
     첫 구간의 시작부터 마지막 구간의 끝까지만 남긴다. 촬영할 때 앞뒤를 잘랐어도 1~2초 서 있는 부분이
     남은 영상이 있어서, 모든 영상에 같은 규칙을 쓴다. (s1 영상에서 서 있을 때 0.01~0.03 m/s,
     천천히 움직일 때 0.06 m/s 이상이었다. MediaPipe는 추적을 시작한 처음 몇 프레임에 좌표가 한 번
     튀어서, 0.5초 이상 이어지는 움직임만 "동작 시작"으로 본다.)

좌표: MediaPipe world landmark (미터, 엉덩이 가운데가 원점, y는 위가 +). npz["data"] 형식은 교수님 p1과 같다.
"""
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TARGET_FPS = 30.0
MAX_GAP_S = 0.5
STILL_SPEED = 0.04
SMOOTH_S = 0.5
MIN_MOVE_S = 0.5
SEQ_LENGTH = 30
STRIDE = 15

# 이름 규칙(동작_세션_각도)을 따르지 않는 과제 3 영상
SPECIAL_NAMES = {"squat_45_01": ("squat", "s0", 45), "squat_90_01": ("squat", "s0", 90)}
NAME_RE = re.compile(r"^(?P<cls>.+?)_(?P<session>s\d+|t[A-Z])_(?P<angle>\d+)")


def parse_name(stem):
    """'lunge_s2_45' -> ('lunge', 's2', 45). 모르는 이름이면 (None, None, None)."""
    if stem in SPECIAL_NAMES:
        return SPECIAL_NAMES[stem]
    m = NAME_RE.match(stem)
    if not m:
        return None, None, None
    return m.group("cls"), m.group("session"), int(m.group("angle"))


def load_npz(path):
    """npz -> 사람이 잡힌 프레임 번호, 3D 좌표 (N,33,3), 그 프레임의 시각(초), 원래 fps 등."""
    z = np.load(path)
    data = z["data"]
    frames = np.unique(data[:, 0]).astype(int)
    world = data[:, 2:5].reshape(len(frames), 33, 3).astype(np.float64)
    fps = float(z["fps"]) if "fps" in z.files else TARGET_FPS
    n_frames = int(z["n_frames"]) if "n_frames" in z.files else int(frames.max()) + 1
    t_all = None
    if "t_ms" in z.files and len(z["t_ms"]) == n_frames:
        t_all = np.asarray(z["t_ms"], dtype=np.float64) / 1000.0
        if np.any(np.diff(t_all) <= 0):  # 시각이 거꾸로 가면 믿지 않는다
            t_all = None
    if t_all is None:
        t_all = np.arange(n_frames) / fps
    return {"frames": frames, "world": world, "t": t_all[frames], "fps": fps, "n_frames": n_frames,
            "t_all": t_all}


def _resample(t, xyz, fps=TARGET_FPS):
    """시각 t(초)에 찍힌 좌표를 1/fps 간격으로 다시 뽑는다 (직선 보간)."""
    t_new = np.arange(t[0], t[-1] + 1e-9, 1.0 / fps)
    flat = xyz.reshape(len(t), -1)
    out = np.empty((len(t_new), flat.shape[1]))
    for c in range(flat.shape[1]):
        out[:, c] = np.interp(t_new, t, flat[:, c])
    return out.reshape(len(t_new), 33, 3)


def joint_speed(seq, fps=TARGET_FPS, smooth_s=SMOOTH_S):
    """프레임마다 33개 관절의 평균 속도(m/s)를 smooth_s초 이동 평균한 값. 길이는 seq와 같다."""
    if len(seq) < 2:
        return np.zeros(len(seq))
    sp = np.linalg.norm(np.diff(seq, axis=0), axis=2).mean(axis=1) * fps
    sp = np.concatenate([sp[:1], sp])
    k = max(1, int(round(smooth_s * fps)))
    return np.convolve(sp, np.ones(k) / k, mode="same")


def moving_span(seq, fps=TARGET_FPS, thr=STILL_SPEED, min_run_s=MIN_MOVE_S):
    """속도가 thr를 넘는 상태가 min_run_s초 이상 이어지는 첫 구간의 시작 ~ 마지막 구간의 끝 (a, b)."""
    sp = joint_speed(seq, fps)
    on = sp > thr
    runs, start = [], None
    for i, v in enumerate(np.append(on, False)):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= int(round(min_run_s * fps)):
                runs.append((start, i))
            start = None
    if not runs:
        return 0, len(seq)
    return runs[0][0], runs[-1][1]


def clean_sequence(path, fill_gaps=True, resample=True, trim_still=True):
    """npz 하나 -> (30fps 구간 목록, 처리 기록).

    세 단계를 하나씩 끌 수 있게 해서, 단계마다 효과를 실험으로 잴 수 있게 했다.
    끈 단계는 교수님 p2처럼 동작한다 (빈 프레임 무시하고 이어 붙이기, 원래 프레임 그대로 쓰기)."""
    raw = load_npz(path)
    frames, world, t = raw["frames"], raw["world"], raw["t"]
    info = {"orig_fps": raw["fps"], "orig_frames": raw["n_frames"],
            "orig_seconds": float(raw["t_all"][-1] - raw["t_all"][0] + 1.0 / raw["fps"]),
            "detected_ratio": len(frames) / max(raw["n_frames"], 1),
            "dt_min_ms": float(np.diff(raw["t_all"]).min() * 1000) if raw["n_frames"] > 1 else 0.0,
            "dt_max_ms": float(np.diff(raw["t_all"]).max() * 1000) if raw["n_frames"] > 1 else 0.0,
            "filled_frames": 0, "split_gaps": 0, "trim_start_s": 0.0, "trim_end_s": 0.0}

    # 1) 빈 곳 찾기: 0.5초보다 길게 빈 곳에서 나눈다
    if fill_gaps:
        gaps = np.diff(t)
        cut = np.where(gaps > MAX_GAP_S)[0]
        info["split_gaps"] = int(len(cut))
        info["filled_frames"] = int(sum(np.diff(frames)[i] - 1 for i in range(len(frames) - 1)
                                        if np.diff(frames)[i] > 1 and gaps[i] <= MAX_GAP_S))
        bounds = [0] + (cut + 1).tolist() + [len(frames)]
        pieces = [(t[a:b], world[a:b]) for a, b in zip(bounds[:-1], bounds[1:]) if b - a >= 2]
    else:
        pieces = [(t, world)]  # 빈 프레임은 그냥 건너뛰고 이어 붙인다 (교수님 p2와 같음)

    # 2) 30fps로 맞추기 (빈 곳도 이 보간으로 함께 채워진다)
    segments = []
    for tt, xyz in pieces:
        if resample:
            segments.append(_resample(tt, xyz))
        else:
            segments.append(xyz.copy())

    # 3) 처음·끝의 정지 구간 자르기
    if trim_still and segments:
        fps_used = TARGET_FPS if resample else raw["fps"]
        if len(segments) == 1:
            a, b = moving_span(segments[0], fps_used)
            info["trim_start_s"] = a / fps_used
            info["trim_end_s"] = (len(segments[0]) - b) / fps_used
            segments[0] = segments[0][a:b]
        else:
            a, _ = moving_span(segments[0], fps_used)
            _, b = moving_span(segments[-1], fps_used)
            info["trim_start_s"] = a / fps_used
            info["trim_end_s"] = (len(segments[-1]) - b) / fps_used
            segments[0] = segments[0][a:]
            segments[-1] = segments[-1][:b]

    segments = [s for s in segments if len(s) >= SEQ_LENGTH]
    fps_used = TARGET_FPS if resample else raw["fps"]
    info["clean_seconds"] = float(sum(len(s) for s in segments) / fps_used)
    return segments, info


def make_windows(segments, length=SEQ_LENGTH, stride=STRIDE):
    """구간 목록 -> 창 배열 (N, length, 33, 3). 창은 한 구간 안에서만 만든다."""
    wins = [seg[s:s + length] for seg in segments for s in range(0, len(seg) - length + 1, stride)]
    if not wins:
        return np.zeros((0, length, 33, 3))
    return np.stack(wins)


def yaw_normalize(W):
    """창마다 몸이 카메라를 정면으로 보게 세로축(y) 둘레로 돌린다.

    창 안의 평균 '왼쪽 엉덩이 - 오른쪽 엉덩이' 방향이 +x가 되도록 x-z 평면에서 회전한다.
    MediaPipe 3D 좌표는 카메라 기준이라, 같은 자세도 몸을 45° 돌리면 숫자가 달라지기 때문이다.
    창 하나에는 같은 각도를 쓰므로 창 안에서 몸이 도는 움직임은 그대로 남는다."""
    W = np.array(W, dtype=np.float64, copy=True)
    v = (W[:, :, 23] - W[:, :, 24]).mean(axis=1)
    th = np.arctan2(v[:, 2], v[:, 0])[:, None, None]
    x, z = W[..., 0].copy(), W[..., 2].copy()
    W[..., 0] = x * np.cos(th) + z * np.sin(th)
    W[..., 2] = -x * np.sin(th) + z * np.cos(th)
    return W


def keypoint_files(folder):
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(p for p in folder.glob("*/*.npz"))
