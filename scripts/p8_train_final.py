"""최종 모델 학습, 그리고 (맨 마지막에 한 번) 테스트 평가.

최종 설정은 세션 단위 교차 검증(scripts/p7_session_cv.py)으로 정했다. 근거는 docs/experiment_log.md 실험 0~5.
  전처리 : 빈 곳 채우기 · 30fps 맞추기 · 앞뒤 정지 구간 자르기 (clean)
  입력   : 창마다 몸을 정면으로 돌림 (yaw), 팔 관절 10개를 뺌 (noarm, 관절 23개 x 3좌표 = 69개 특징),
           창 길이 60프레임 = 2초 (w60), 창 간격 15프레임
  모델   : 1D CNN (utils/models.py의 ActionCNN)
  학습   : Adam, 학습률 0.001에서 30에포크 동안 코사인 모양으로 0까지 줄임 (cos), 배치 16, 마지막 에포크 모델을 씀
           (검증 데이터를 보고 에포크를 고르지 않는다)

사용:
  python scripts/p8_train_final.py          학습 데이터(data/raw_keypoints) 전부로 학습
                                            -> checkpoints/final_cnn.pth, checkpoints/final_config.json
  python scripts/p8_train_final.py --test   저장한 모델로 테스트(data/test_keypoints)를 평가한다.
                                            모델을 더 이상 고치지 않을 때, 맨 마지막에 한 번만 쓴다.
                                            -> results/test_final_metrics.json, test_final_predictions.csv,
                                               confusion_matrix_test_final.png
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import p7_session_cv as cv  # noqa: E402
from utils.models import ActionCNN  # noqa: E402
from utils.motion_data import clean_sequence, keypoint_files, make_windows, parse_name, yaw_normalize  # noqa: E402

FINAL = "clean+yaw+noarm+cnn+cos+w60"
SEED = 0
CKPT = ROOT / "checkpoints" / "final_cnn.pth"
CONFIG = ROOT / "checkpoints" / "final_config.json"
TEST_DIR = ROOT / "data" / "test_keypoints"
OUT_DIR = ROOT / "results"


def to_input(W, keep):
    """창 (N, T, 33, 3) -> 모델 입력 (N, T, 관절 수 x 3): 몸을 정면으로 돌린 뒤 팔 관절을 뺀다."""
    W = yaw_normalize(W)[:, :, keep]
    return W.reshape(len(W), W.shape[1], -1).astype(np.float32)


def load_final():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    model = ActionCNN(n_features=cfg["n_features"], num_classes=len(cfg["classes"]))
    model.load_state_dict(torch.load(CKPT, map_location="cpu"))
    model.eval()
    return model, cfg


def predict_proba(model, X):
    with torch.no_grad():
        return torch.softmax(model(torch.tensor(X)), dim=1).numpy()


def train():
    videos = cv.load_videos(FINAL)
    X, y = cv.stack(videos)
    print(f"학습 영상 {len(videos)}개, 창 {len(y)}개 (창 하나 = {X.shape[1]}프레임 x 특징 {X.shape[2]}개)")
    _, _, train_acc, model = cv.train_one(X, y, None, None, SEED, cv.EPOCHS, "cnn", cosine=True)
    CKPT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), CKPT)
    cfg = {"condition": FINAL, "classes": cv.CLASSES, "window": cv.window_length(FINAL), "stride": 15,
           "fps": 30, "joints_kept": cv.KEEP_NOARM, "n_features": int(X.shape[2]), "seed": SEED,
           "epochs": cv.EPOCHS, "train_windows": int(len(y)), "train_acc": train_acc,
           "train_videos": [v["name"] for v in videos]}
    CONFIG.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"학습 정확도 {train_acc * 100:.1f}%")
    print(f"저장: {CKPT}, {CONFIG}")


def evaluate_test():
    model, cfg = load_final()
    names = cfg["classes"]
    rows, y_true, y_pred = [], [], []
    for path in keypoint_files(TEST_DIR):
        cls, session, angle = parse_name(path.stem)
        if cls is None or cls not in names:
            print(f"  이름 규칙과 다른 파일 건너뜀: {path.name}")
            continue
        segments, _ = clean_sequence(path)
        W = make_windows(segments, length=cfg["window"], stride=cfg["stride"])
        if not len(W):
            print(f"  창을 만들 수 없을 만큼 짧음: {path.name}")
            continue
        P = predict_proba(model, to_input(W, cfg["joints_kept"]))
        pw = P.argmax(1)
        t = names.index(cls)
        video_pred = int(P.mean(0).argmax())  # 영상 하나의 답 = 창 확률의 평균이 가장 큰 클래스
        y_true += [t] * len(pw)
        y_pred += pw.tolist()
        rows.append({"file": path.name, "session": session, "angle": angle, "true": cls,
                     "pred": names[video_pred], "windows": len(pw), "window_acc": float((pw == t).mean()),
                     "pred_counts": np.bincount(pw, minlength=len(names)).tolist()})
    if not rows:
        print("테스트 키포인트가 없어.")
        return
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    cm = np.zeros((len(names), len(names)), dtype=int)
    for a, b in zip(y_true, y_pred):
        cm[a, b] += 1

    def group(key):
        out = {}
        for k in sorted({r[key] for r in rows}, key=str):
            rs = [r for r in rows if r[key] == k]
            n = sum(r["windows"] for r in rs)
            out[str(k)] = {"window_acc": sum(r["window_acc"] * r["windows"] for r in rs) / n,
                           "videos_correct": sum(r["true"] == r["pred"] for r in rs), "videos": len(rs)}
        return out

    metrics = {"condition": cfg["condition"], "classes": names,
               "window_acc": float((y_true == y_pred).mean()),
               "video_acc": float(np.mean([r["true"] == r["pred"] for r in rows])),
               "by_angle": group("angle"), "by_session": group("session"),
               "confusion_matrix_windows": cm.tolist(), "videos": rows}
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "test_final_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(OUT_DIR / "test_final_predictions.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["file", "session", "angle", "true", "pred", "windows", "window_acc"])
        for r in rows:
            w.writerow([r["file"], r["session"], r["angle"], r["true"], r["pred"], r["windows"], f"{r['window_acc']:.3f}"])
    from p5_evaluate import plot_confusion
    plot_confusion(cm, names, OUT_DIR / "confusion_matrix_test_final.png",
                   f"Final model, test ({len(y_true)} windows, {len(rows)} videos)")
    print(f"\n테스트 창 정확도 {metrics['window_acc'] * 100:.1f}%, 영상 정확도 "
          f"{sum(r['true'] == r['pred'] for r in rows)}/{len(rows)}")
    for k, v in metrics["by_angle"].items():
        print(f"  {k:>3}°: 창 {v['window_acc'] * 100:5.1f}%, 영상 {v['videos_correct']}/{v['videos']}")
    for k, v in metrics["by_session"].items():
        print(f"  {k}: 창 {v['window_acc'] * 100:5.1f}%, 영상 {v['videos_correct']}/{v['videos']}")
    for r in rows:
        print(f"  {r['file']:24s} 정답 {r['true']:12s} 예측 {r['pred']:12s} 창 {r['window_acc'] * 100:5.1f}% {r['pred_counts']}")
    print(f"저장: {OUT_DIR / 'test_final_metrics.json'}, test_final_predictions.csv, confusion_matrix_test_final.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="테스트 평가 (맨 마지막에 한 번만)")
    args = ap.parse_args()
    evaluate_test() if args.test else train()
