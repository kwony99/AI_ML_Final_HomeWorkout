"""데모 영상: 학습에 쓰지 않은 영상 6개를 이어 붙이고, 영상 위에 예측·정답·확신도를 보여 준다.

과제 가이드의 데모 조건에 맞췄다.
  - 길이 1~3분 (약 2분 10초), 학습·검증에 쓰지 않은 영상만 사용, 세 클래스가 모두 나옴
  - 모델이 틀리는 장면 포함 (동작 사이에 걷는 구간, 90° 점핑잭), 모델 설명 글은 넣지 않음 (처음에 클래스 이름만)

화면
  - 위: PREDICTION (모델의 답), ANSWER (정답), CORRECT / WRONG / NO ANSWER, 클래스별 확률 막대 (확신도)
  - 틀린 프레임은 빨간 테두리
  - 아래: 클립 전체의 정답 줄(ANSWER)과 예측 줄(PRED), 틀린 곳(빨간 점), 지금 위치

예측 방법 (최종 모델 그대로, p8_train_final.py)
  - 매 프레임, 그때까지의 최근 2초(30fps로 맞춘 60프레임)를 모델에 넣는다. 그래서 답은 실제 동작보다 늦게 바뀐다.
  - 최근 1초 평균 관절 속도가 0.04 m/s 미만이면 세 동작이 아니라고 보고 답하지 않는다 (STANDING STILL).
  - 깜빡이지 않게 최근 0.5초 동안의 확률을 평균 내서 보여 준다.
  - 각 클립은 영상 시작 2초 뒤부터 보여 준다 (2초 창이 다 찬 뒤).

정답
  - 테스트 영상: 파일 이름의 클래스. 보여 주는 구간은 동작하는 부분만 골랐다.
  - 연속 동작 영상(mixed_tA_45): data/demo_labels/mixed_tA_45.csv. 영상을 0.25초 간격으로 보며 직접 표시했다.
    동작 사이에 서 있거나 걷는 구간은 none (세 동작 어디에도 속하지 않음).
  - 판정: 정답이 동작인데 모델이 다른 동작 → WRONG, 모델이 답하지 않음 → NO ANSWER.
          정답이 none인데 모델이 동작을 말함 → WRONG, 답하지 않음 → CORRECT.

사용: python scripts/p9_demo.py
  -> results/demo_final.mp4 (E-class 제출용, 레포에는 올리지 않음)
  -> results/demo_final_frames.csv (프레임마다 정답·예측·확률), 클립별 맞힌 비율은 화면에 출력
원본 영상(data/demo_videos, data/test_videos)은 얼굴이 나와서 레포에 없다. 영상이 없으면 화면(mp4)은 만들지 않고,
키포인트만으로 같은 프레임별 예측(results/demo_final_frames.csv)을 다시 만든다.
ffmpeg가 있으면 H.264로, 없으면 OpenCV 기본 코덱(mp4v)으로 저장한다.
"""
import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from p8_train_final import load_final, predict_proba, to_input  # noqa: E402
from utils.motion_data import MAX_GAP_S, STILL_SPEED, _resample, load_npz  # noqa: E402
from utils.video_io import open_video, read_frame  # noqa: E402

OUT_W, OUT_H, OUT_FPS = 720, 1280, 30
SMOOTH_S = 0.5
TITLE_S = 3.5
NAMES = {"jumping_jack": "JUMPING JACK", "lunge": "LUNGE", "squat": "SQUAT", "none": "NONE (between exercises)"}
COLORS = {"jumping_jack": (0, 165, 255), "lunge": (75, 180, 60), "squat": (220, 120, 40),
          "none": (150, 150, 150), "still": (150, 150, 150), "gap": (90, 90, 90), "wait": (90, 90, 90)}
STATUS_COLORS = {"CORRECT": (70, 170, 40), "WRONG": (40, 40, 220), "NO ANSWER": (120, 120, 120)}
LIGHT_RED = (90, 90, 255)  # 어두운 바탕 위의 빨간 글자
FONT, FONT_B = cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX

# 클립: (영상, 키포인트, 보여 줄 구간 시작·끝(초), 정답, 위에 쓰는 설명)
# 정답이 클래스 이름이면 클립 전체가 그 동작, .csv면 구간별 정답 파일
CLIPS = [
    ("data/demo_videos/mixed/mixed_tA_45.mp4", "data/demo_keypoints/mixed/mixed_tA_45.npz", 2.0, None,
     "data/demo_labels/mixed_tA_45.csv", "1/6  Person A, new room, 45 deg, 3 exercises in a row"),
    ("data/test_videos/squat/squat_tB_45.mp4", "data/test_keypoints/squat/squat_tB_45.npz", 2.0, 17.0,
     "squat", "2/6  Person B (different person), 45 deg"),
    ("data/test_videos/lunge/lunge_tB_45.mp4", "data/test_keypoints/lunge/lunge_tB_45.npz", 2.0, 17.0,
     "lunge", "3/6  Person B (different person), 45 deg"),
    ("data/test_videos/jumping_jack/jumping_jack_tB_45.mp4", "data/test_keypoints/jumping_jack/jumping_jack_tB_45.npz",
     2.0, 14.0, "jumping_jack", "4/6  Person B (different person), 45 deg"),
    ("data/test_videos/lunge/lunge_tA_90.mp4", "data/test_keypoints/lunge/lunge_tA_90.npz", 2.0, 14.0,
     "lunge", "5/6  Person A, side view 90 deg (angle not in training)"),
    ("data/test_videos/jumping_jack/jumping_jack_tA_90.mp4", "data/test_keypoints/jumping_jack/jumping_jack_tA_90.npz",
     2.0, 20.0, "jumping_jack", "6/6  Person A, side view 90 deg (angle not in training)"),
]
# MediaPipe Pose 뼈대 연결
EDGES = [(11, 12), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
         (24, 26), (26, 28), (28, 30), (30, 32), (28, 32), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
         (17, 19), (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20), (0, 1), (1, 2), (2, 3), (3, 7),
         (0, 4), (4, 5), (5, 6), (6, 8), (9, 10)]


def frame_predictions(npz_path, model, cfg):
    """프레임마다 (상태, 확률). 상태: 'wait'(창이 안 참) / 'still'(거의 안 움직임) / 'gap'(사람 못 잡음) / 'ok'."""
    raw = load_npz(npz_path)
    t_det, world, t_all = raw["t"], raw["world"], raw["t_all"]
    fps = cfg["fps"]
    T = cfg["window"]
    t_new = np.arange(t_det[0], t_det[-1] + 1e-9, 1.0 / fps)
    seq = _resample(t_det, world, fps)
    # 사람을 0.5초보다 오래 못 잡은 곳은 보간한 값이라 믿지 않는다
    bad = np.zeros(len(t_new), dtype=bool)
    for i in np.where(np.diff(t_det) > MAX_GAP_S)[0]:
        bad |= (t_new > t_det[i]) & (t_new < t_det[i + 1])
    keep = cfg["joints_kept"]
    sp = np.linalg.norm(np.diff(seq[:, keep], axis=0), axis=2).mean(axis=1) * fps
    sp = np.concatenate([sp[:1], sp])

    state = np.full(len(t_all), "wait", dtype=object)
    idx_win, wins = [], []
    for i, t in enumerate(t_all):
        k = int(np.searchsorted(t_new, t, side="right"))
        if k < T:
            continue
        if bad[k - T:k].any():
            state[i] = "gap"
            continue
        if sp[k - fps:k].mean() < STILL_SPEED:
            state[i] = "still"
            continue
        state[i] = "ok"
        idx_win.append(i)
        wins.append(seq[k - T:k])
    probs = np.full((len(t_all), len(cfg["classes"])), np.nan)
    if wins:
        probs[idx_win] = predict_proba(model, to_input(np.stack(wins), keep))
    smooth = np.full_like(probs, np.nan)  # 최근 0.5초 평균 (답이 있는 프레임만)
    for i in range(len(t_all)):
        if state[i] != "ok":
            continue
        lo = np.searchsorted(t_all, t_all[i] - SMOOTH_S, side="left")
        smooth[i] = np.nanmean(probs[lo:i + 1], axis=0)
    return state, smooth, raw


def read_labels(path):
    with open(path, encoding="utf-8-sig") as f:
        return [(float(r["start_s"]), float(r["end_s"]), r["label"].strip()) for r in csv.DictReader(f)]


def label_at(segments, t):
    for a, b, lab in segments:
        if a <= t < b:
            return lab
    return "none"


def judge(gt, state, pred):
    if gt == "none":
        if state == "ok":
            return "WRONG"
        return "CORRECT" if state == "still" else "NO ANSWER"
    if state != "ok":
        return "NO ANSWER"
    return "CORRECT" if pred == gt else "WRONG"


def text(img, s, org, scale, color, thick=2, font=FONT):
    cv2.putText(img, s, org, font, scale, color, thick, cv2.LINE_AA)


def text_w(s, scale, thick=2, font=FONT):
    return cv2.getTextSize(s, font, scale, thick)[0][0]


def shade(img, y0, y1, alpha=0.62):
    roi = img[y0:y1]
    img[y0:y1] = cv2.addWeighted(roi, 1 - alpha, np.full_like(roi, 18), alpha, 0)


def draw_skeleton(img, p2):
    h, w = img.shape[:2]
    pts = [(int(x * w), int(y * h)) for x, y in p2[:, :2]]
    for a, b in EDGES:
        cv2.line(img, pts[a], pts[b], (255, 255, 255), 3, cv2.LINE_AA)
    for p in pts:
        cv2.circle(img, p, 4, (40, 220, 255), -1, cv2.LINE_AA)


def draw_top(img, caption, pred_key, pred_text, gt, status, probs, classes):
    shade(img, 0, 246)
    text(img, caption, (20, 30), 0.58, (210, 210, 210), 1)
    text(img, "PREDICTION", (20, 62), 0.55, (180, 180, 180), 1)
    text(img, pred_text, (20, 106), 1.45 if len(pred_text) <= 12 else 1.15, COLORS[pred_key], 3, FONT_B)
    sw = text_w(status, 0.8, 2)
    x0 = OUT_W - 20 - sw - 28
    cv2.rectangle(img, (x0, 66), (OUT_W - 20, 108), STATUS_COLORS[status], -1)
    text(img, status, (x0 + 14, 98), 0.8, (255, 255, 255), 2)
    text(img, "ANSWER", (20, 142), 0.55, (180, 180, 180), 1)
    text(img, NAMES[gt], (120, 142), 0.75, (255, 255, 255), 2)
    for r, c in enumerate(classes):
        y = 160 + r * 28
        text(img, NAMES[c], (20, y + 19), 0.55, (230, 230, 230), 1)
        bx0, bx1 = 190, OUT_W - 100
        cv2.rectangle(img, (bx0, y), (bx1, y + 22), (70, 70, 70), -1)
        if probs is not None:
            cv2.rectangle(img, (bx0, y), (bx0 + int((bx1 - bx0) * probs[r]), y + 22), COLORS[c], -1)
            text(img, f"{probs[r] * 100:3.0f}%", (bx1 + 12, y + 19), 0.6, (230, 230, 230), 1)


BAR_X0, BAR_X1 = 110, OUT_W - 20


def timeline_strips(gt_cols, pred_cols, wrong):
    """클립 전체를 아래 줄의 가로 폭에 맞게 줄인다 (클립마다 한 번만 계산)."""
    n = len(gt_cols)
    xs = np.linspace(0, n, BAR_X1 - BAR_X0, endpoint=False).astype(int)
    return (np.array([gt_cols[k] for k in xs], dtype=np.uint8), np.array([pred_cols[k] for k in xs], dtype=np.uint8),
            np.array([wrong[k] for k in xs]), n)


def draw_bottom(img, strips, i, t_rel):
    gt_strip, pred_strip, wr, n = strips
    y0 = OUT_H - 112
    shade(img, y0, OUT_H)
    x0, x1 = BAR_X0, BAR_X1
    for name, strip, y in [("ANSWER", gt_strip, y0 + 14), ("PRED", pred_strip, y0 + 44)]:
        text(img, name, (20, y + 18), 0.55, (210, 210, 210), 1)
        img[y:y + 22, x0:x1] = strip[None]
    wy = y0 + 72
    img[wy:wy + 6, x0:x1][:, wr] = STATUS_COLORS["WRONG"]
    x = x0 + int((x1 - x0) * i / max(n - 1, 1))
    cv2.line(img, (x, y0 + 8), (x, wy + 10), (255, 255, 255), 3)
    text(img, f"{t_rel:5.1f} s", (20, OUT_H - 14), 0.55, (210, 210, 210), 1)
    text(img, "red mark = wrong", (x0, OUT_H - 14), 0.55, LIGHT_RED, 2)


def title_frames(classes):
    img = np.full((OUT_H, OUT_W, 3), 24, dtype=np.uint8)

    def center(s, y, scale, color, thick=2, font=FONT):
        text(img, s, ((OUT_W - text_w(s, scale, thick, font)) // 2, y), scale, color, thick, font)

    center("HOME WORKOUT RECOGNITION", 430, 1.15, (255, 255, 255), 2, FONT_B)
    for r, c in enumerate(classes):
        center(NAMES[c], 540 + r * 70, 1.3, COLORS[c], 3, FONT_B)
    center("All clips: videos never used for training", 820, 0.7, (210, 210, 210), 1)
    center("PREDICTION = model output    ANSWER = true exercise", 870, 0.62, (210, 210, 210), 1)
    center("Red frame = wrong", 910, 0.62, LIGHT_RED, 2)
    return [img] * int(TITLE_S * OUT_FPS)


def open_writer(out):
    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OUT_W}x{OUT_H}",
               "-r", str(OUT_FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        return (lambda f: proc.stdin.write(f.tobytes())), (lambda: (proc.stdin.close(), proc.wait()))
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), OUT_FPS, (OUT_W, OUT_H))
    return vw.write, vw.release


def render_clip(write, clip, model, cfg, rows):
    video, npz, start, end, answer, caption = clip
    video, npz = ROOT / video, ROOT / npz
    if not npz.exists():
        print(f"  ! 키포인트가 없어서 건너뜀: {npz.name}")
        return None
    classes = cfg["classes"]
    state, smooth, raw = frame_predictions(npz, model, cfg)
    t_rel = raw["t_all"] - raw["t_all"][0]
    segments = read_labels(ROOT / answer) if answer.endswith(".csv") else None
    end = t_rel[-1] + 1e-9 if end is None else end
    shown = np.where((t_rel >= start) & (t_rel < end))[0]

    gts, preds, keys, stats = [], [], [], []
    for i in shown:
        gt = label_at(segments, t_rel[i]) if segments else answer
        if state[i] == "ok":
            key = classes[int(np.nanargmax(smooth[i]))]
            ptext = NAMES[key]
        else:
            key = state[i]
            ptext = {"still": "STANDING STILL", "gap": "NO PERSON", "wait": "WAITING"}[key]
        gts.append(gt)
        keys.append(key)
        preds.append(ptext)
        stats.append(judge(gt, state[i], key))
    n = len(stats)
    summary = {"clip": caption, "file": video.name, "seconds": n / OUT_FPS,
               "correct": stats.count("CORRECT") / n, "wrong": stats.count("WRONG") / n,
               "no_answer": stats.count("NO ANSWER") / n}
    if not video.exists():
        # 영상이 없으면 화면은 건너뛰고, 키포인트로 계산한 프레임별 예측만 기록한다
        print(f"  영상이 없어서 화면은 건너뛰고 프레임별 예측만 기록: {video.name}")
        for k, i in enumerate(shown):
            rows.append([caption.split()[0], video.name, f"{t_rel[i]:.3f}", gts[k], state[i], keys[k], stats[k]]
                        + [f"{p:.3f}" if state[i] == "ok" else "" for p in smooth[i]])
        return summary
    strips = timeline_strips([COLORS[g] for g in gts], [COLORS[k] for k in keys], [s == "WRONG" for s in stats])

    z = np.load(npz)
    d2 = z["data_2d"].reshape(-1, 33, z["data_2d"].shape[1])  # p1은 프레임마다 관절 33줄을 순서대로 저장한다
    p2_by_frame = {int(fr[0, 0]): fr[:, 2:4] for fr in d2}

    cap, rotation = open_video(video)
    pos = {int(i): k for k, i in enumerate(shown)}
    i = 0
    while i <= shown[-1]:
        ok, frame = read_frame(cap, rotation)
        if not ok:
            break
        if i in pos:
            k = pos[i]
            img = cv2.resize(frame, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
            if i in p2_by_frame:
                draw_skeleton(img, p2_by_frame[i])
            probs = smooth[i] if state[i] == "ok" else None
            draw_top(img, caption, keys[k], preds[k], gts[k], stats[k], probs, classes)
            if stats[k] == "WRONG":
                cv2.rectangle(img, (0, 0), (OUT_W - 1, OUT_H - 1), STATUS_COLORS["WRONG"], 12)
            draw_bottom(img, strips, k, t_rel[i])
            write(img)
            rows.append([caption.split()[0], video.name, f"{t_rel[i]:.3f}", gts[k], state[i], keys[k], stats[k]]
                        + [f"{p:.3f}" if state[i] == "ok" else "" for p in smooth[i]])
        i += 1
    cap.release()
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "demo_final.mp4"))
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model, cfg = load_final()
    have_video = any((ROOT / c[0]).exists() for c in CLIPS)
    if have_video:
        write, close = open_writer(out)
        for f in title_frames(cfg["classes"]):
            write(f)
    else:
        print("원본 영상이 없어서 데모 영상(mp4)은 만들지 않고, 키포인트로 프레임별 예측만 다시 계산한다.")
        write, close = (lambda f: None), (lambda: None)
    rows, summary = [], []
    for clip in CLIPS:
        print(f"클립 {clip[5]} ...")
        s = render_clip(write, clip, model, cfg, rows)
        if s:
            summary.append(s)
    close()

    csv_path = out.with_name(out.stem + "_frames.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["clip", "file", "time_s", "answer", "state", "pred", "status"]
                   + [f"p_{c}" for c in cfg["classes"]])
        w.writerows(rows)
    total = TITLE_S + sum(s["seconds"] for s in summary)
    if have_video:
        print(f"\n저장: {out} (약 {total:.0f}초 = {int(total // 60)}분 {int(total % 60)}초), 프레임별 기록: {csv_path}")
    else:
        print(f"\n프레임별 기록: {csv_path} (영상 없이 키포인트로 계산)")
    print("클립별 (보여 준 프레임 중 CORRECT / WRONG / NO ANSWER 비율)")
    for s in summary:
        print(f"  {s['clip']:60s} {s['seconds']:5.1f}초  {s['correct'] * 100:5.1f}% / {s['wrong'] * 100:5.1f}% / "
              f"{s['no_answer'] * 100:5.1f}%")


if __name__ == "__main__":
    main()
