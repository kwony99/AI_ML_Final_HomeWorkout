"""데이터 확인표: 영상마다 원래 상태와 전처리 결과를 표로 만든다 (보고서 데이터셋 부분용).

data/raw_keypoints (학습·검증), data/test_keypoints (테스트), data/demo_keypoints (데모)의 npz를 모두 읽어서
  세션·각도, 원래 fps·길이, 사람 잡힘 비율, 프레임 간격(최소~최대), 채운 프레임 수,
  앞뒤에서 잘라낸 정지 구간, 전처리 뒤 길이, 30프레임 창 개수
를 results/data_summary.csv 에 저장하고 화면에 보여 준다. 마지막에 클래스별 합계도 보여 준다.

사용: python scripts/p6_data_summary.py
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils.motion_data import clean_sequence, keypoint_files, make_windows, parse_name  # noqa: E402

SPLITS = [("train", ROOT / "data" / "raw_keypoints"), ("test", ROOT / "data" / "test_keypoints"),
          ("demo", ROOT / "data" / "demo_keypoints")]
OUT = ROOT / "results" / "data_summary.csv"
COLS = ["split", "class", "file", "session", "angle", "orig_fps", "orig_s", "detected_%", "dt_min_ms",
        "dt_max_ms", "filled_frames", "split_gaps", "trim_start_s", "trim_end_s", "clean_s", "windows"]


def main():
    rows = []
    for split, folder in SPLITS:
        for path in keypoint_files(folder):
            cls, session, angle = parse_name(path.stem)
            segments, info = clean_sequence(path)
            rows.append({
                "split": split, "class": path.parent.name, "file": path.name,
                "session": session or "?", "angle": "" if angle is None else angle,
                "orig_fps": f"{info['orig_fps']:.1f}", "orig_s": f"{info['orig_seconds']:.1f}",
                "detected_%": f"{info['detected_ratio'] * 100:.1f}",
                "dt_min_ms": f"{info['dt_min_ms']:.1f}", "dt_max_ms": f"{info['dt_max_ms']:.1f}",
                "filled_frames": info["filled_frames"], "split_gaps": info["split_gaps"],
                "trim_start_s": f"{info['trim_start_s']:.1f}", "trim_end_s": f"{info['trim_end_s']:.1f}",
                "clean_s": f"{info['clean_seconds']:.1f}", "windows": len(make_windows(segments)),
            })
            if cls is None:
                print(f"! 이름 규칙(동작_세션_각도)에 안 맞는 파일: {path.relative_to(ROOT)}")
            elif cls != path.parent.name and split != "demo":
                print(f"! 파일 이름의 동작({cls})과 폴더({path.parent.name})가 달라: {path.relative_to(ROOT)}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)

    print(f"{'split':5s} {'file':26s} {'세션':4s} {'각도':>4s} {'fps':>5s} {'원래초':>6s} {'잡힘%':>6s} "
          f"{'간격ms':>11s} {'채움':>4s} {'앞자름':>5s} {'뒤자름':>5s} {'남은초':>6s} {'창':>4s}")
    for r in rows:
        print(f"{r['split']:5s} {r['file']:26s} {r['session']:4s} {str(r['angle']):>4s} {r['orig_fps']:>5s} "
              f"{r['orig_s']:>6s} {r['detected_%']:>6s} {r['dt_min_ms']:>5s}~{r['dt_max_ms']:<5s} "
              f"{r['filled_frames']:>4} {r['trim_start_s']:>5s} {r['trim_end_s']:>5s} {r['clean_s']:>6s} "
              f"{r['windows']:>4}")

    print("\n클래스별 합계 (영상 수 / 창 수)")
    for split in ("train", "test", "demo"):
        part = [r for r in rows if r["split"] == split]
        if not part:
            continue
        by = {}
        for r in part:
            v, n = by.get(r["class"], (0, 0))
            by[r["class"]] = (v + 1, n + r["windows"])
        print(f"  {split}: " + ", ".join(f"{c} {v}개/{n}창" for c, (v, n) in sorted(by.items())))
    print(f"\n저장: {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
