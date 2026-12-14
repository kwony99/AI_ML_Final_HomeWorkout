"""세션 단위 교차 검증: 촬영 세션 하나(s1, s2, s3)를 통째로 검증에 두고 나머지로 학습한다.

왜 이렇게 재나
  교수님 p2는 클래스마다 영상 1개를 무작위로 검증에 둔다. 그러면 검증 영상 3개가 시드에 따라 바뀌고,
  같은 날·같은 옷·같은 장소에서 찍은 영상이 학습과 검증에 섞인다. 세션을 통째로 빼면
  "처음 보는 장소·옷·팔 자세"에서 얼마나 맞히는지를 재게 되고, 세 세션을 돌아가며 빼서 평균을 낸다.
  s0(과제 3 스쿼트 45°)은 세션이 하나뿐이라 항상 학습에 둔다. 테스트(tA, tB)는 여기서 쓰지 않는다.

조건 (하나씩 바꿔서 효과를 잰다. '+'로 이어 붙여 함께 쓸 수 있다. 예: yaw+noarm)
  base  : 교수님 p2와 같은 창 (잡힌 프레임 그대로, 원본 3D 좌표)
  yaw   : 창마다 몸을 정면으로 돌리기 (utils/motion_data.py의 yaw_normalize)
  clean : 빈 곳 채우기·30fps 맞추기·앞뒤 정지 구간 자르기 (clean_sequence)
  both  : clean+yaw 와 같음
  noarm : 팔 관절(팔꿈치·손목·손가락, 13~22번 10개)을 입력에서 뺀다. 세션마다 팔 자세가 달라서
          모델이 팔 모양으로 동작을 고르는지 확인하려고 넣었다.
  cnn   : 모델만 교수님 MLP 대신 1D CNN(utils/models.py의 ActionCNN)으로 바꾼다. 학습 설정은 같다.
  cos   : 학습률을 처음 0.001에서 마지막 에포크에 0이 되도록 코사인 모양으로 줄인다.
          학습률이 끝까지 그대로면 에포크마다 검증 정확도가 크게 흔들려서, 마지막 에포크 값이 운에 따라 달라진다.
  w45, w60 : 창 길이를 30프레임(1초) 대신 45프레임(1.5초), 60프레임(2초)으로 한다. 간격(stride)은 15 그대로.
          천천히 할 때 동작 사이에 거의 서 있는 1초짜리 창은 어떤 동작인지 알 수 없어서 넣었다.

모델은 교수님 p3의 ActionMLP (cnn을 붙이면 ActionCNN), 학습 설정은 p3와 같다 (Adam 0.001, 배치 16, 30에포크).
결과는 마지막 에포크의 검증 정확도로 본다. "에포크 중 최고"는 검증 데이터를 보고 고른 값이라
실제보다 좋게 나오므로 참고로만 같이 적는다.

사용: python scripts/p7_session_cv.py                (네 조건 × 세션 3개 × 시드 3개)
      python scripts/p7_session_cv.py --conditions base yaw --seeds 0 1 2
결과: results/cv_results.json, results/cv_summary.csv
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from p3_train_mlp import ActionMLP  # noqa: E402
from utils.models import ActionCNN  # noqa: E402
from utils.motion_data import (clean_sequence, keypoint_files, load_npz, make_windows,  # noqa: E402
                               parse_name, yaw_normalize)

DATA_DIR = ROOT / "data" / "raw_keypoints"
OUT_DIR = ROOT / "results"
CLASSES = ["jumping_jack", "lunge", "squat"]  # 교수님 p2의 labels.json과 같은 순서 (폴더 이름 정렬)
VAL_SESSIONS = ["s1", "s2", "s3"]
BATCH_SIZE, EPOCHS, LR = 16, 30, 0.001


ARM_JOINTS = list(range(13, 23))  # 팔꿈치 13·14, 손목 15·16, 손가락 17~22
KEEP_NOARM = [j for j in range(33) if j not in ARM_JOINTS]


def parts(condition):
    p = set(condition.split("+"))
    if "both" in p:
        p |= {"clean", "yaw"}
    return p


def window_length(condition):
    for t in parts(condition):
        if t.startswith("w") and t[1:].isdigit():
            return int(t[1:])
    return 30


def video_windows(path, condition):
    """영상 하나 -> 창 (N, 창 길이, 관절 수, 3)."""
    p = parts(condition)
    if "clean" in p:
        segments, _ = clean_sequence(path)
    else:
        segments = [load_npz(path)["world"]]
    W = make_windows(segments, length=window_length(condition))
    if "yaw" in p and len(W):
        W = yaw_normalize(W)  # 몸 방향은 팔을 빼기 전에 엉덩이 선으로 잰다
    if "noarm" in p:
        W = W[:, :, KEEP_NOARM]
    return W.astype(np.float32)


def load_videos(condition):
    videos = []
    for path in keypoint_files(DATA_DIR):
        cls, session, angle = parse_name(path.stem)
        if cls is None or cls != path.parent.name:
            print(f"  이름 규칙과 다른 파일 건너뜀: {path.name}")
            continue
        W = video_windows(path, condition)
        if len(W):
            videos.append({"name": path.stem, "cls": cls, "label": CLASSES.index(cls),
                           "session": session, "angle": angle, "X": W.reshape(len(W), W.shape[1], -1)})
    return videos


def stack(videos):
    X = np.concatenate([v["X"] for v in videos])
    y = np.concatenate([np.full(len(v["X"]), v["label"]) for v in videos]).astype(np.int64)
    return X, y


def train_one(X_tr, y_tr, X_va, y_va, seed, epochs=EPOCHS, model_name="mlp", cosine=False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr)),
                        batch_size=BATCH_SIZE, shuffle=True, generator=g)
    if model_name == "cnn":
        model = ActionCNN(n_features=X_tr.shape[2], num_classes=len(CLASSES))
    else:
        model = ActionMLP(input_size=X_tr.shape[1] * X_tr.shape[2], num_classes=len(CLASSES))
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs) if cosine else None
    loss_fn = nn.CrossEntropyLoss()
    Xv = None if X_va is None else torch.tensor(X_va)
    curve, pred = [], None
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
        if sched is not None:
            sched.step()
        if Xv is not None:
            model.eval()
            with torch.no_grad():
                pred = model(Xv).argmax(1).numpy()
            curve.append(float((pred == y_va).mean()))
    model.eval()
    with torch.no_grad():
        train_acc = float((model(torch.tensor(X_tr)).argmax(1).numpy() == y_tr).mean())
    return pred, curve, train_acc, model


def run(conditions, seeds, epochs=EPOCHS):
    results = []
    for cond in conditions:
        videos = load_videos(cond)
        for val_s in VAL_SESSIONS:
            tr = [v for v in videos if v["session"] != val_s]
            va = [v for v in videos if v["session"] == val_s]
            X_tr, y_tr = stack(tr)
            X_va, y_va = stack(va)
            for seed in seeds:
                model_name = "cnn" if "cnn" in parts(cond) else "mlp"
                pred, curve, train_acc, _ = train_one(X_tr, y_tr, X_va, y_va, seed, epochs, model_name,
                                                      cosine="cos" in parts(cond))
                cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
                for t, p in zip(y_va, pred):
                    cm[t, p] += 1
                per_video, i = {}, 0
                for v in va:
                    n = len(v["X"])
                    pv = pred[i:i + n]
                    i += n
                    per_video[v["name"]] = {"acc": float((pv == v["label"]).mean()),
                                            "pred_counts": np.bincount(pv, minlength=len(CLASSES)).tolist()}
                results.append({"condition": cond, "val_session": val_s, "seed": seed,
                                "n_train": int(len(y_tr)), "n_val": int(len(y_va)), "train_acc": train_acc,
                                "last": curve[-1], "best": max(curve), "curve": curve,
                                "confusion": cm.tolist(), "per_video": per_video})
                print(f"{cond:6s} 검증={val_s} 시드={seed} | 학습 {len(y_tr)}창 {train_acc*100:5.1f}% | "
                      f"검증 {len(y_va)}창 마지막 {curve[-1]*100:5.1f}% 최고 {max(curve)*100:5.1f}%")
    return results


def summarize(results, conditions):
    rows = []
    for cond in conditions:
        r = [x for x in results if x["condition"] == cond]
        fold_means = {s: np.mean([x["last"] for x in r if x["val_session"] == s]) for s in VAL_SESSIONS}
        seed_means = [np.mean([x["last"] for x in r if x["seed"] == sd]) for sd in sorted({x["seed"] for x in r})]
        cm = np.sum([x["confusion"] for x in r], axis=0)
        rows.append({"condition": cond,
                     "last_mean": float(np.mean(seed_means)), "last_std": float(np.std(seed_means)),
                     "best_mean": float(np.mean([x["best"] for x in r])),
                     **{f"val_{s}": float(fold_means[s]) for s in VAL_SESSIONS},
                     **{f"recall_{c}": float(cm[i, i] / cm[i].sum()) for i, c in enumerate(CLASSES)}})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="+", default=["base", "yaw", "clean", "both"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    args = ap.parse_args()
    results = run(args.conditions, args.seeds, args.epochs)
    rows = summarize(results, args.conditions)
    OUT_DIR.mkdir(exist_ok=True)
    old = OUT_DIR / "cv_results.json"
    if old.exists():  # 전에 잰 조건은 남기고, 이번에 잰 조건만 새 결과로 바꾼다
        prev = json.load(open(old, encoding="utf-8"))
        results = [r for r in prev["runs"] if r["condition"] not in args.conditions] + results
        conds = list(dict.fromkeys([r["condition"] for r in results]))
        rows = summarize(results, conds)
    with open(OUT_DIR / "cv_results.json", "w", encoding="utf-8") as f:
        json.dump({"classes": CLASSES, "summary": rows, "runs": results}, f, ensure_ascii=False, indent=1)
    with open(OUT_DIR / "cv_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    print("\n조건별 결과 (마지막 에포크 검증 정확도, 세션 3개 평균, 시드 3개의 평균 ± 표준편차)")
    for r in rows:
        print(f"  {r['condition']:6s} {r['last_mean']*100:5.1f}% ± {r['last_std']*100:4.1f}%  "
              f"(s1 {r['val_s1']*100:5.1f}, s2 {r['val_s2']*100:5.1f}, s3 {r['val_s3']*100:5.1f}) "
              f"| 클래스별 맞힌 비율: " + ", ".join(f"{c} {r['recall_'+c]*100:.0f}%" for c in CLASSES)
              + f" | 참고: 에포크 중 최고 평균 {r['best_mean']*100:.1f}%")
    print(f"\n저장: {OUT_DIR / 'cv_results.json'}, {OUT_DIR / 'cv_summary.csv'}")


if __name__ == "__main__":
    main()
