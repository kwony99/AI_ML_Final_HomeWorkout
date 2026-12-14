"""추가 확인: 다른 폰(24fps, 60fps)으로 찍은 영상이 들어오면 '30fps 맞추기'가 필요한가?

왜 했나
  빈 곳 채우기·30fps 맞추기·정지 구간 자르기(clean)는 지금 데이터에서 정확도를 거의 바꾸지 못했다
  (실험 5 설정 99.0% → 최종 99.2%). 지금 영상은 거의 다 30fps라서다. 그런데 모델은 "60프레임"을 보므로,
  fps가 다른 폰 영상이면 창 하나가 담는 시간이 바뀐다 (24fps면 2.5초, 60fps면 1초).
  최종 모델을 정한 뒤(12/15) 이것을 검증 데이터로 확인했다. 모델은 바꾸지 않았고 테스트 데이터는 쓰지 않는다.

방법
  p7_session_cv.py와 똑같이 세션 하나(s1, s2, s3)를 검증에 두고 나머지로 학습한다 (시드 0, 1, 2, 마지막 에포크).
  학습한 모델로 검증 세션을 세 번 잰다.
    normal : 찍은 그대로 (약 30fps)
    fps24  : 같은 키포인트를 24fps 카메라로 찍은 것처럼 다시 만든 것 (t = k/24초에서 선형 보간)
    fps60  : 같은 방법으로 60fps
  조건: 실험 5 설정(yaw+noarm+cnn+cos+w60, 30fps 맞추기 없음) vs 최종 설정(clean+..., 30fps 맞추기 있음)

결과 (12/15)
  실험 5 설정: normal 99.0% ± 0.2%, fps24 99.8% ± 0.1%, fps60 93.4% ± 0.8% (s2 86.2%)
  최종 설정  : normal 99.2% ± 0.0%, fps24 99.2% ± 0.0%, fps60 99.2% ± 0.0%
  → 60fps 영상에서 맞추기가 없으면 60프레임 창이 1초가 되어, 실험 5에서 고친 "1초 창에는 선 모습만 담기는" 문제가
    돌아온다. 24fps는 창이 2.5초로 길어져서 둘 다 괜찮다.

사용: python scripts/p7c_fps_check.py   (약 2분)
결과: results/fps_check.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import utils.motion_data as md  # noqa: E402
import p7_session_cv as cv  # noqa: E402

CONDITIONS = ["yaw+noarm+cnn+cos+w60", "clean+yaw+noarm+cnn+cos+w60"]
SEEDS = [0, 1, 2]
_load = md.load_npz
FAKE = {"fps": None}  # None이면 찍은 그대로


def load_retimed(path):
    """키포인트를 다른 fps의 카메라로 찍은 것처럼 다시 만든다 (FAKE['fps']가 None이면 그대로)."""
    raw = _load(path)
    if FAKE["fps"] is None:
        return raw
    t, w = raw["t"], raw["world"]
    t_new = np.arange(t[0], t[-1] + 1e-9, 1.0 / FAKE["fps"])
    flat = w.reshape(len(w), -1)
    out = np.stack([np.interp(t_new, t, flat[:, j]) for j in range(flat.shape[1])], 1).reshape(len(t_new), 33, 3)
    new = dict(raw)
    new.update({"t": t_new, "t_all": t_new, "world": out.astype(np.float32), "frames": np.arange(len(t_new)),
                "fps": float(FAKE["fps"]), "n_frames": len(t_new)})
    return new


md.load_npz = load_retimed   # clean_sequence 안에서 쓰는 것
cv.load_npz = load_retimed   # clean이 없을 때 video_windows가 쓰는 것


def videos_at(cond, fps):
    FAKE["fps"] = fps
    try:
        return cv.load_videos(cond)
    finally:
        FAKE["fps"] = None


def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        return float((model(torch.tensor(X)).argmax(1).numpy() == y).mean())


def main():
    results = {}
    for cond in CONDITIONS:
        vids = {"normal": videos_at(cond, None), "fps24": videos_at(cond, 24.0), "fps60": videos_at(cond, 60.0)}
        rows = []
        for val_s in cv.VAL_SESSIONS:
            X_tr, y_tr = cv.stack([v for v in vids["normal"] if v["session"] != val_s])
            val = {k: cv.stack([v for v in vs if v["session"] == val_s]) for k, vs in vids.items()}
            for seed in SEEDS:
                t0 = time.time()
                _, curve, _, model = cv.train_one(X_tr, y_tr, *val["normal"], seed, cv.EPOCHS, "cnn", cosine=True)
                r = {"val_session": val_s, "seed": seed, "normal": curve[-1],
                     "fps24": accuracy(model, *val["fps24"]), "fps60": accuracy(model, *val["fps60"]),
                     "n_windows": {k: int(len(v[1])) for k, v in val.items()}}
                rows.append(r)
                print(f"{cond:30s} 검증={val_s} 시드={seed} | 그대로 {r['normal']*100:5.1f}%  24fps {r['fps24']*100:5.1f}%  "
                      f"60fps {r['fps60']*100:5.1f}%  ({time.time() - t0:.0f}초)")
        summary = {}
        for key in ("normal", "fps24", "fps60"):
            seed_means = [np.mean([r[key] for r in rows if r["seed"] == s]) for s in SEEDS]
            summary[key] = {"mean": float(np.mean(seed_means)), "std": float(np.std(seed_means)),
                            **{f"val_{s}": float(np.mean([r[key] for r in rows if r["val_session"] == s]))
                               for s in cv.VAL_SESSIONS}}
        results[cond] = {"summary": summary, "runs": rows}
    out = ROOT / "results" / "fps_check.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n요약 (세션 단위 검증, 마지막 에포크, 시드 3개 평균 ± 표준편차)")
    for cond, r in results.items():
        s = r["summary"]
        print(f"  {cond:30s} 그대로 {s['normal']['mean']*100:.1f} ± {s['normal']['std']*100:.1f}  "
              f"24fps {s['fps24']['mean']*100:.1f} ± {s['fps24']['std']*100:.1f}  "
              f"60fps {s['fps60']['mean']*100:.1f} ± {s['fps60']['std']*100:.1f} (s2 {s['fps60']['val_s2']*100:.1f})")
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
