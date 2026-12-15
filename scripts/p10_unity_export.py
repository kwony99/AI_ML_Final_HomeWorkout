"""유니티 데모 화면용 내보내기: 데모 6클립의 3D 관절, 예측, 정답, 원본 영상 프레임.

과제 3처럼 파이썬이 CSV로 내보내고 유니티가 읽어서 3D로 재생한다.
클립, 보여 주는 구간, 예측 방법은 p9_demo.py를 그대로 불러 써서, 유니티 화면의 예측·확률은 OpenCV 데모와 같다.
(실행이 끝나면 results/demo_final_frames.csv와 한 줄씩 대조해서 같은지 확인한다.)

나오는 것 (results/unity/)
  clips.csv               클립 목록: 번호, 위에 쓰는 설명, 영상 파일, 프레임 수, 촬영 각도, 프레임 JPG가 있는지
  clipN_pose.csv          교수님 CSV 형식 (frame,landmark,x,y,z,visibility). 미터, y는 위가 +, z는 카메라에서 멀어지는 쪽
                          - 몸 방향: 모델 입력과 같이, 그 프레임까지의 최근 2초 창의 엉덩이 방향으로 정면을 맞춘다 (yaw)
                          - 높이: 프레임마다 발 6점 중 가장 낮은 점을 바닥(y=0)에 둔다 (과제 3과 같음)
                          - 사람을 못 잡은 프레임은 앞뒤를 이은 좌표에 visibility 0
  clipN_pred.csv          프레임마다 정답, 상태, 예측, 판정, 확률(0.5초 평균, p9와 같음), 폰 방향(cam_yaw_deg)
  frames/clipN/00000.jpg  원본 영상 프레임 608x1080 (2D 관절 포함, 가려진 관절은 속이 빈 원).
                          얼굴이 나와서 레포에는 올리지 않는다. 영상이 없으면 이 폴더 없이 CSV만 만든다.

폰 방향: 카메라 좌표에서 폰은 엉덩이 앞쪽(z가 작은 쪽)에 있다. 몸을 yaw만큼 돌리면 폰도 같이 돌아서
  폰 위치 = (-sin(yaw), 0, -cos(yaw)) 방향이 된다. 유니티는 이 방향에 폰 모양을 그린다.

사용: python scripts/p10_unity_export.py   (그다음 유니티에서 메뉴 HomeWorkout -> 장면 만들기)
"""
import argparse
import csv
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from p8_train_final import load_final  # noqa: E402
from p9_demo import CLIPS, EDGES, NAMES, frame_predictions, judge, label_at, read_labels  # noqa: E402
from utils.motion_data import _resample, parse_name  # noqa: E402
from utils.video_io import open_video, read_frame  # noqa: E402

OUT_DIR = ROOT / "results" / "unity"
FRAME_W, FRAME_H = 608, 1080
JPG_QUALITY = 88
HIDDEN_VIS = 0.5  # 이보다 낮으면 '가려진 관절'로 그린다 (유니티 화면과 같은 기준)
FOOT = [27, 28, 29, 30, 31, 32]
PRED_TEXT = {"still": "STANDING STILL", "gap": "NO PERSON", "wait": "WAITING"}


def read_pose(npz_path):
    """npz -> 프레임별 3D 좌표·visibility (영상의 모든 프레임 길이, 못 잡은 프레임은 NaN / 0)와 2D 좌표."""
    z = np.load(npz_path)
    data, data_2d = z["data"], z["data_2d"]
    n_frames = int(z["n_frames"])
    world = np.full((n_frames, 33, 3), np.nan)
    vis = np.zeros((n_frames, 33))
    p2 = np.full((n_frames, 33, 2), np.nan)
    v2 = np.zeros((n_frames, 33))
    f = data[:, 0].astype(int)
    j = data[:, 1].astype(int)
    world[f, j] = data[:, 2:5]
    vis[f, j] = data[:, 5]
    f2 = data_2d[:, 0].astype(int)
    j2 = data_2d[:, 1].astype(int)
    p2[f2, j2] = data_2d[:, 2:4]
    v2[f2, j2] = data_2d[:, 5]
    return world, vis, p2, v2


def window_yaw(seq, k, T):
    """모델 입력과 같은 회전 각도: 창 seq[k-T:k]의 평균 '왼쪽 엉덩이 - 오른쪽 엉덩이'가 +x가 되는 각도 (라디안)."""
    a = max(0, k - T)
    b = max(a + 1, k) if k > 0 else min(len(seq), T)
    v = (seq[a:b, 23] - seq[a:b, 24]).mean(axis=0)
    return float(np.arctan2(v[2], v[0]))


def turn_and_floor(P, th):
    """yaw 회전 (utils.motion_data.yaw_normalize와 같은 식) 뒤 가장 낮은 발을 y=0에 둔다."""
    Q = P.copy()
    x, z = P[:, 0], P[:, 2]
    Q[:, 0] = x * np.cos(th) + z * np.sin(th)
    Q[:, 2] = -x * np.sin(th) + z * np.cos(th)
    Q[:, 1] -= Q[FOOT, 1].min()
    return Q


def draw_frame(frame, p2, v2):
    img = cv2.resize(frame, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)
    if np.isnan(p2).any():
        return img
    pts = [(int(x * FRAME_W), int(y * FRAME_H)) for x, y in p2]
    for a, b in EDGES:
        cv2.line(img, pts[a], pts[b], (255, 255, 255), 3, cv2.LINE_AA)
    for p, v in zip(pts, v2):
        if v >= HIDDEN_VIS:
            cv2.circle(img, p, 5, (40, 220, 255), -1, cv2.LINE_AA)
        else:  # 가려진 관절: 속이 빈 원
            cv2.circle(img, p, 6, (60, 60, 60), -1, cv2.LINE_AA)
            cv2.circle(img, p, 6, (40, 220, 255), 2, cv2.LINE_AA)
    return img


def export_clip(c, clip, model, cfg, out_dir, with_frames):
    video, npz, start, end, answer, caption = clip
    video, npz = ROOT / video, ROOT / npz
    if not npz.exists():
        print(f"  ! 키포인트가 없어서 건너뜀: {npz.name}")
        return None
    classes = cfg["classes"]
    fps, T = cfg["fps"], cfg["window"]

    # 예측: p9와 같은 함수
    state, smooth, raw = frame_predictions(npz, model, cfg)
    t_all, t_det = raw["t_all"], raw["t"]
    t_rel = t_all - t_all[0]
    segments = read_labels(ROOT / answer) if answer.endswith(".csv") else None
    end = t_rel[-1] + 1e-9 if end is None else end
    shown = np.where((t_rel >= start) & (t_rel < end))[0]

    # 모델이 보는 30fps 시퀀스 (창의 회전 각도를 구할 때 씀)
    t_new = np.arange(t_det[0], t_det[-1] + 1e-9, 1.0 / fps)
    seq = _resample(t_det, raw["world"], fps)
    world, vis, p2, v2 = read_pose(npz)
    det = ~np.isnan(world[:, 0, 0])

    pose_rows, pred_rows, src = [], [], []
    for k, i in enumerate(shown):
        gt = label_at(segments, t_rel[i]) if segments else answer
        if state[i] == "ok":
            key = classes[int(np.nanargmax(smooth[i]))]
            ptext = NAMES[key]
        else:
            key = state[i]
            ptext = PRED_TEXT[key]
        status = judge(gt, state[i], key)
        kk = int(np.searchsorted(t_new, t_all[i], side="right"))
        th = window_yaw(seq, kk, T)
        if det[i]:
            P, V = world[i], vis[i]
        else:  # 못 잡은 프레임: 30fps 시퀀스에서 가장 가까운 시각의 좌표, visibility 0
            P, V = seq[min(max(kk - 1, 0), len(seq) - 1)], np.zeros(33)
        Q = turn_and_floor(P, th)
        for j in range(33):
            pose_rows.append([k, j, f"{Q[j, 0]:.4f}", f"{Q[j, 1]:.4f}", f"{Q[j, 2]:.4f}", f"{V[j]:.3f}"])
        probs = [f"{p:.3f}" if state[i] == "ok" else "" for p in smooth[i]]
        pred_rows.append([k, f"{t_rel[i]:.3f}", gt, NAMES[gt], state[i], key, ptext, status] + probs
                         + [f"{np.degrees(th):.1f}"])
        src.append(i)

    tag = f"clip{c}"
    with open(out_dir / f"{tag}_pose.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "landmark", "x", "y", "z", "visibility"])
        w.writerows(pose_rows)
    with open(out_dir / f"{tag}_pred.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "time_s", "answer", "answer_text", "state", "pred", "pred_text", "status"]
                   + [f"p_{c_}" for c_ in classes] + ["cam_yaw_deg"])
        w.writerows(pred_rows)

    has_frames = False
    if with_frames and video.exists():
        fdir = out_dir / "frames" / tag
        if fdir.exists():
            shutil.rmtree(fdir)
        fdir.mkdir(parents=True)
        pos = {int(i): k for k, i in enumerate(src)}
        cap, rotation = open_video(video)
        i = 0
        while i <= src[-1]:
            ok, frame = read_frame(cap, rotation)
            if not ok:
                break
            if i in pos:
                img = draw_frame(frame, p2[i], v2[i])
                cv2.imwrite(str(fdir / f"{pos[i]:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, JPG_QUALITY])
            i += 1
        cap.release()
        n_saved = len(list(fdir.glob("*.jpg")))
        has_frames = n_saved == len(src)
        if not has_frames:
            print(f"  ! 프레임 수가 맞지 않음: 저장 {n_saved}, 필요 {len(src)}")
    elif with_frames:
        print(f"  영상이 없어서 프레임 JPG는 건너뜀 (유니티 왼쪽 칸은 비어 보임): {video.name}")

    _, _, angle = parse_name(video.stem)
    rows = [[r[0], r[1], r[2], r[4], r[5], r[7]] + r[8:11] for r in pred_rows]
    return {"clip": c, "caption": caption, "file": video.name, "frames": len(src),
            "angle": angle if angle is not None else "", "has_frames": int(has_frames), "rows": rows}


def check_against_p9(infos):
    """results/demo_final_frames.csv(OpenCV 데모의 프레임별 기록)와 정답·상태·예측·판정·확률이 같은지 본다."""
    path = ROOT / "results" / "demo_final_frames.csv"
    if not path.exists():
        print("  (demo_final_frames.csv가 없어서 대조는 건너뜀. p9_demo.py를 먼저 돌리면 대조할 수 있다)")
        return True
    with open(path, encoding="utf-8-sig") as f:
        ref = [r for r in csv.reader(f)][1:]
    mine = []
    for info in infos:
        for r in info["rows"]:
            # p9 열: clip, file, time_s, answer, state, pred, status, p_jj, p_lunge, p_squat
            mine.append([f"{info['clip']}/6", info["file"], r[1], r[2], r[3], r[4], r[5]] + r[6:9])

    def prob_close(a, b):  # 확률은 소수 셋째 자리 반올림이라, 컴퓨터에 따라 0.001 차이가 날 수 있다
        if a == b:
            return True
        try:
            return abs(float(a) - float(b)) <= 0.0015
        except ValueError:
            return False

    bad, rounding = [], 0
    for k, (a, b) in enumerate(zip(ref, mine)):
        if a[:7] != b[:7] or not all(prob_close(x, y) for x, y in zip(a[7:], b[7:])):
            bad.append(k)
        elif a != b:
            rounding += 1
    same = len(ref) == len(mine) and not bad
    if same:
        note = f" (확률 0.001 반올림 차이 {rounding}프레임)" if rounding else ""
        print(f"  p9와 대조: {len(mine)}프레임 모두 같음 (정답, 상태, 예측, 판정, 확률){note}")
    else:
        print(f"  ! p9와 다름: 줄 수 {len(ref)} vs {len(mine)}, 다른 줄 {len(bad)}개 (처음: {bad[:3]})")
        for k in bad[:3]:
            print("    p9 :", ref[k])
            print("    p10:", mine[k])
    return same


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--no-frames", action="store_true", help="프레임 JPG 없이 CSV만 만든다")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, cfg = load_final()
    infos = []
    for c, clip in enumerate(CLIPS, start=1):
        print(f"클립 {clip[5]} ...")
        info = export_clip(c, clip, model, cfg, out_dir, not args.no_frames)
        if info:
            infos.append(info)
    with open(out_dir / "clips.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip", "caption", "file", "frames", "angle", "has_frames"])
        for s in infos:
            w.writerow([s["clip"], s["caption"], s["file"], s["frames"], s["angle"], s["has_frames"]])
    total = sum(s["frames"] for s in infos)
    print(f"\n저장: {out_dir}  (클립 {len(infos)}개, {total}프레임 = 30fps로 {total / 30:.1f}초)")
    check_against_p9(infos)


if __name__ == "__main__":
    main()
