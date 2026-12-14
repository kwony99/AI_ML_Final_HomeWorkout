"""Week 14 실습 4단계: 학습에 안 쓴 테스트 영상으로 베이스라인 MLP를 평가하고,
정확도와 혼동 행렬을 그림으로 results/ 에 저장한다. README.md의 결과 칸도 채운다.
테스트 영상이 아직 없으면 검증 데이터의 혼동 행렬(confusion_matrix_val.png)만 만든다.

p2_create_dataset.py -> p3_train_mlp.py 를 돌린 다음에 실행:
    python scripts/p5_evaluate.py           (학습·검증만 잰다)
    python scripts/p5_evaluate.py --test    (테스트까지 잰다. 마지막 모델을 정한 뒤 한 번만 쓴다)
테스트를 여러 번 보고 모델을 고치면 테스트 점수가 실제보다 좋게 나오기 때문에, --test를 붙일 때만 잰다.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
# 창(30프레임, stride 15)을 만드는 방법을 학습 때와 똑같이 쓰려고 p2 함수를 그대로 가져온다
from p2_create_dataset import load_raw_keypoints, create_sequences  # noqa: E402

DATA_DIR = ROOT / "data" / "dataset"
TRAIN_KP_DIR = ROOT / "data" / "raw_keypoints"
TEST_DIR = ROOT / "data" / "test_keypoints"
MODEL_PATH = ROOT / "checkpoints" / "best_mlp.pth"
OUT_DIR = ROOT / "results"
README = ROOT / "README.md"
MARK_START, MARK_END = "<!-- RESULTS_START -->", "<!-- RESULTS_END -->"
BLUE = "#006CB8"


def load_predict_fn(n_classes):
    """학습한 MLP를 불러와 '창 배열 -> 클래스별 확률' 함수로 돌려준다."""
    import torch
    from p3_train_mlp import ActionMLP

    model = ActionMLP(num_classes=n_classes)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    model.eval()

    def predict(X):
        with torch.no_grad():
            logits = model(torch.as_tensor(np.asarray(X, dtype=np.float32)))
            return torch.softmax(logits, dim=1).numpy()

    return predict


def window_accuracy(predict, X, y):
    if len(y) == 0:
        return float("nan")
    return float((predict(X).argmax(axis=1) == y).mean())


def keypoint_files(class_dir):
    return sorted(list(class_dir.glob("*.npz")) + list(class_dir.glob("*.npy")))


def evaluate_test(predict, labels, test_dir=TEST_DIR):
    """테스트 영상마다 30프레임 창으로 예측한다.
    창 단위 결과와, 영상 단위 결과(창 확률 평균 -> p4_predict.py와 같은 방식) 둘 다 돌려준다."""
    y_true, y_pred, videos = [], [], []
    if not test_dir.exists():
        return y_true, y_pred, videos
    for class_dir in sorted(p for p in test_dir.iterdir() if p.is_dir()):
        if class_dir.name not in labels:
            print(f"[건너뜀] 학습에 없는 클래스 폴더: {class_dir.name}")
            continue
        true_id = labels[class_dir.name]
        for path in keypoint_files(class_dir):
            sequences = create_sequences(load_raw_keypoints(path))
            if not sequences:
                print(f"[건너뜀] 30프레임보다 짧음: {path.name}")
                continue
            probs = predict(np.asarray(sequences, dtype=np.float32))
            win = probs.argmax(axis=1)
            y_true += [true_id] * len(win)
            y_pred += win.tolist()
            videos.append({"file": f"{class_dir.name}/{path.name}", "true_id": true_id,
                           "pred_id": int(probs.mean(axis=0).argmax()),
                           "windows": int(len(win)), "window_acc": float((win == true_id).mean())})
    return y_true, y_pred, videos


def confusion(y_true, y_pred, n):
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def plot_confusion(cm, names, path, title):
    rows = cm.sum(axis=1, keepdims=True)
    pct = np.divide(cm, rows, out=np.zeros(cm.shape), where=rows > 0)
    fig, ax = plt.subplots(figsize=(4.8, 4.2), dpi=150)
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{cm[i, j]}\n({pct[i, j]:.0%})", ha="center", va="center", fontsize=9,
                    color="white" if pct[i, j] > 0.6 else "#222222")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=15)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_accuracy(acc, path):
    keys = ["train", "val", "test_window", "test_video"]
    names = ["Train", "Val", "Test\n(windows)", "Test\n(videos)"]
    vals = [acc.get(k, float("nan")) for k in keys]
    fig, ax = plt.subplots(figsize=(5.2, 3.3), dpi=150)
    bars = ax.bar(names, [0.0 if np.isnan(v) else v for v in vals], color=BLUE, width=0.55)
    for b, v in zip(bars, vals):
        y = 0.0 if np.isnan(v) else v
        ax.text(b.get_x() + b.get_width() / 2, y + 0.02, "n/a" if np.isnan(v) else f"{v:.0%}",
                ha="center", va="bottom", fontsize=9, color="#222222")
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylabel("Accuracy")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.set_title("Baseline MLP accuracy (30-frame windows, stride 15)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def count_videos(names):
    out = {}
    for n in names:
        tr = TRAIN_KP_DIR / n
        te = TEST_DIR / n
        out[n] = (len(keypoint_files(tr)) if tr.exists() else 0, len(keypoint_files(te)) if te.exists() else 0)
    return out


def results_markdown(names, acc, videos, counts):
    pct = lambda v: "n/a" if v is None or np.isnan(v) else f"{v:.0%}"  # noqa: E731
    n_ok = sum(v["pred_id"] == v["true_id"] for v in videos)
    lines = ["**데이터 (영상 개수)**", "", "| 클래스 | 학습·검증 (raw_keypoints) | 테스트 (test_keypoints) |",
             "|---|---|---|"]
    lines += [f"| {n} | {counts[n][0]} | {counts[n][1]} |" for n in names]
    lines += ["", "**정확도** (30프레임 창 기준, 영상 단위는 창 확률 평균)", "", "| 구분 | 정확도 |", "|---|---|",
              f"| 학습 (train) | {pct(acc.get('train'))} |", f"| 검증 (val) | {pct(acc.get('val'))} |",
              f"| 테스트 (창) | {pct(acc.get('test_window'))} |",
              f"| 테스트 (영상 {len(videos)}개) | {n_ok}/{len(videos)} = {pct(acc.get('test_video'))} |", "",
              "![accuracy](results/accuracy.png)", "",
              ("![confusion matrix](results/confusion_matrix.png)" if videos
               else "![validation confusion matrix](results/confusion_matrix_val.png)"), ""]
    if videos:
        lines += ["**테스트 영상별 예측**", "", "| 파일 | 정답 | 예측 | 창 정확도 |", "|---|---|---|---|"]
        lines += [f"| {v['file']} | {names[v['true_id']]} | {names[v['pred_id']]} | {pct(v['window_acc'])} |"
                  for v in videos]
    return "\n".join(lines)


def update_readme(text, readme=README):
    if not readme.exists():
        return False
    s = readme.read_text(encoding="utf-8")
    if MARK_START not in s or MARK_END not in s:
        return False
    a = s.index(MARK_START) + len(MARK_START)
    b = s.index(MARK_END)
    readme.write_text(s[:a] + "\n" + text + "\n" + s[b:], encoding="utf-8")
    return True


def main():
    labels = json.loads((DATA_DIR / "labels.json").read_text(encoding="utf-8"))
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    predict = load_predict_fn(len(names))

    acc = {"train": window_accuracy(predict, np.load(DATA_DIR / "X_train.npy"), np.load(DATA_DIR / "y_train.npy")),
           "val": window_accuracy(predict, np.load(DATA_DIR / "X_val.npy"), np.load(DATA_DIR / "y_val.npy"))}
    if "--test" in sys.argv:
        y_true, y_pred, videos = evaluate_test(predict, labels)
    else:
        y_true, y_pred, videos = [], [], []

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cm = None
    # 검증 혼동 행렬은 늘 만든다 (테스트 영상이 아직 없을 때도 결과 그림을 남기려고)
    X_val, y_val = np.load(DATA_DIR / "X_val.npy"), np.load(DATA_DIR / "y_val.npy")
    cm_val = confusion(y_val.astype(int).tolist(), predict(X_val).argmax(axis=1).tolist(), len(names)) \
        if len(y_val) else None
    if cm_val is not None:
        plot_confusion(cm_val, names, OUT_DIR / "confusion_matrix_val.png",
                       f"Validation confusion matrix ({len(y_val)} windows)")
    if y_true:
        acc["test_window"] = float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))
        acc["test_video"] = float(np.mean([v["pred_id"] == v["true_id"] for v in videos]))
        cm = confusion(y_true, y_pred, len(names))
        plot_confusion(cm, names, OUT_DIR / "confusion_matrix.png",
                       f"Baseline MLP, test ({len(y_true)} windows, {len(videos)} videos)")
    else:
        if "--test" in sys.argv:
            print("! 테스트 키포인트가 아직 없어서 검증 데이터 혼동 행렬(confusion_matrix_val.png)만 만들었어.")
        else:
            print("! 테스트는 재지 않았어 (마지막에 --test를 붙여서 한 번만 잰다). 검증 혼동 행렬만 만들었어.")
    plot_accuracy(acc, OUT_DIR / "accuracy.png")

    with open(OUT_DIR / "test_predictions.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["file", "true", "pred", "windows", "window_acc"])
        for v in videos:
            w.writerow([v["file"], names[v["true_id"]], names[v["pred_id"]], v["windows"], f"{v['window_acc']:.3f}"])
    counts = count_videos(names)
    metrics = {"labels": labels, "accuracy": acc, "confusion_matrix_windows": None if cm is None else cm.tolist(),
               "confusion_matrix_val_windows": None if cm_val is None else cm_val.tolist(),
               "test_videos": [{**v, "true": names[v["true_id"]], "pred": names[v["pred_id"]]} for v in videos],
               "video_counts": {n: {"train_val": c[0], "test": c[1]} for n, c in counts.items()}}
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== 결과 ===")
    for k in ["train", "val", "test_window", "test_video"]:
        if k in acc:
            print(f"{k:12s}: {acc[k]:.1%}")
    for v in videos:
        print(f"  {v['file']}: 정답 {names[v['true_id']]} -> 예측 {names[v['pred_id']]} (창 {v['windows']}개)")
    saved = [OUT_DIR / "accuracy.png", OUT_DIR / "confusion_matrix_val.png"] + ([OUT_DIR / "confusion_matrix.png"] if cm is not None else [])
    print("그림 저장: " + ", ".join(str(x) for x in saved))
    if update_readme(results_markdown(names, acc, videos, counts)):
        print("README.md 결과 칸도 채웠어.")
    print("다음: python make_github_folder.py")


if __name__ == "__main__":
    main()
