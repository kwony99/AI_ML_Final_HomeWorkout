"""틀린 창 분석 (실험 5의 진단에 쓴 코드).

세션 하나를 검증에 두고 p7과 같은 방법으로 학습한 뒤 (시드 3개),
  1) 영상마다 창 하나하나가 맞았는지 한 줄로 보여 준다.  . = 3번 다 맞음, x = 가끔 틀림, X = 과반 틀림
     그리고 틀린 창과 맞은 창의 관절 평균 속도(m/s)를 비교한다.
  2) 관절 가리기: 검증 창 중 '스쿼트·런지인데 점핑잭으로 틀린 창'에서 관절 묶음 하나만 남기고
     나머지를 학습 데이터 평균값으로 바꿨을 때도 점핑잭으로 나오는지 본다. 그 묶음이 오답의 원인일수록 높다.

사용: python scripts/p7b_error_analysis.py --condition yaw+noarm+cos --val s2
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import p7_session_cv as cv  # noqa: E402

GROUPS = {"head(0-10)": range(0, 11), "shoulders(11,12)": [11, 12], "hips(23,24)": [23, 24],
          "knees(25,26)": [25, 26], "ankles+feet(27-32)": range(27, 33)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default="yaw+noarm+cos")
    ap.add_argument("--val", default="s2")
    args = ap.parse_args()
    cond = args.condition
    videos = cv.load_videos(cond)
    tr = [v for v in videos if v["session"] != args.val]
    va = [v for v in videos if v["session"] == args.val]
    X_tr, y_tr = cv.stack(tr)
    X_va, y_va = cv.stack(va)
    T = X_tr.shape[1]
    keep = cv.KEEP_NOARM if "noarm" in cv.parts(cond) else list(range(33))
    J = len(keep)
    groups = {k: [keep.index(j) for j in g if j in keep] for k, g in GROUPS.items()}
    mean = X_tr.reshape(len(X_tr), T, J, 3).mean(axis=0)
    model_name = "cnn" if "cnn" in cv.parts(cond) else "mlp"

    preds, models = [], []
    for seed in [0, 1, 2]:
        pred, _, _, model = cv.train_one(X_tr, y_tr, X_va, y_va, seed, cv.EPOCHS, model_name,
                                         cosine="cos" in cv.parts(cond))
        preds.append(pred)
        models.append(model)
    P = np.array(preds)

    print(f"== 1) 창별 정답 여부 (조건 {cond}, 검증 {args.val}) ==")
    i = 0
    for v in va:
        n = len(v["X"])
        wrong = (P[:, i:i + n] != v["label"]).mean(0)
        i += n
        Xw = v["X"].reshape(n, T, J, 3)
        sp = np.linalg.norm(np.diff(Xw, axis=1), axis=3).mean(axis=(1, 2)) * 30
        print(f"{v['name']:22s} " + "".join("X" if w > 0.5 else ("x" if w > 0 else ".") for w in wrong))
        if (wrong > 0.5).any():
            print(f"{'':22s} 관절 평균 속도: 틀린 창 {sp[wrong > 0.5].mean():.2f} m/s, 맞은 창 {sp[wrong <= 0.5].mean():.2f} m/s")

    print("\n== 2) 관절 가리기: 스쿼트·런지인데 점핑잭으로 틀린 창 ==")
    for seed, (pred, model) in enumerate(zip(preds, models)):
        wrong = (y_va != 0) & (pred == 0)
        if not wrong.any():
            print(f"시드 {seed}: 해당 창 없음")
            continue
        Xw = X_va[wrong].reshape(-1, T, J, 3)
        print(f"시드 {seed}: {wrong.sum()}창")
        for name, idx in groups.items():
            Xo = np.broadcast_to(mean, Xw.shape).copy()
            Xo[:, :, idx] = Xw[:, :, idx]
            with torch.no_grad():
                p2 = model(torch.tensor(Xo.reshape(len(Xo), T, -1).astype(np.float32))).argmax(1).numpy()
            print(f"   {name:20s} 만 남겨도 점핑잭 {np.mean(p2 == 0) * 100:5.1f}%")


if __name__ == "__main__":
    main()
