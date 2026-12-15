"""깃허브에 올릴 파일만 ../final_project_github 폴더에 모은다 (Week 14 PDF 26~28쪽 기준).

올림: README.md, requirements.txt(지금 환경의 버전으로 이 스크립트가 작성), scripts/(p1~p10), utils/, docs/실험 기록,
      data/raw_keypoints, data/test_keypoints, data/demo_keypoints, data/dataset/labels.json, checkpoints/, results/,
      unity/HomeWorkoutViewer의 스크립트와 설정 (유니티 데모 화면)
뺌:   영상(raw_videos, test_videos, output), data/processed, data/dataset의 npy(p2가 다시 만듦),
      results/unity (p10이 다시 만듦, 프레임 그림에 얼굴이 나옴), 유니티 Library 등 자동 생성 폴더,
      __pycache__, .vscode, 과제 3 파일
사용: python make_github_folder.py
      -> 열린 폴더 안의 것을 전부 선택해서 깃허브 'Upload files' 창에 끌어다 놓기
"""
import os
import platform
import shutil
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DST = ROOT.parent / "final_project_github"
MARK = ROOT / ".made_github_folder"  # 이 스크립트가 만든 폴더인지 표시 (복사본 밖에 둠)
MAX_MB = 25  # 깃허브 웹 업로드 한도 (파일 하나당)

FILES = [
    "README.md", "make_github_folder.py",
    "scripts/__init__.py", "scripts/p1_create_raw_keypoints.py", "scripts/p1_local_extract.py",
    "scripts/p1_2_post_processing.py", "scripts/p2_create_dataset.py", "scripts/p3_train_mlp.py",
    "scripts/p4_predict.py", "scripts/p5_evaluate.py", "scripts/p6_data_summary.py",
    "scripts/p7_session_cv.py", "scripts/p7b_error_analysis.py", "scripts/p7c_fps_check.py", "scripts/p8_train_final.py", "scripts/p9_demo.py",
    "scripts/p10_unity_export.py", "docs/experiment_log.md",
    "utils/__init__.py", "utils/viser_test.py", "utils/motion_data.py", "utils/models.py", "utils/video_io.py",
    "data/dataset/labels.json", "checkpoints/best_mlp.pth",
    "checkpoints/final_cnn.pth", "checkpoints/final_config.json",
    "results/accuracy.png", "results/confusion_matrix.png", "results/confusion_matrix_val.png",
    "results/metrics.json", "results/test_predictions.csv", "results/data_summary.csv",
    "results/cv_results.json", "results/cv_summary.csv", "results/fps_check.json",
    "results/demo_final_frames.csv",  # 데모 영상(mp4)은 가이드대로 E-class에만 내고 레포에는 넣지 않는다
    "data/demo_labels/mixed_tA_45.csv",
    "results/test_final_metrics.json", "results/test_final_predictions.csv", "results/confusion_matrix_test_final.png",
]
# 테스트를 마지막에 한 번 잴 때(p5 --test, p8 --test) 생기는 파일. 그 전에는 없는 게 정상이다.
TEST_ONLY = {"results/confusion_matrix.png", "results/test_final_metrics.json", "results/test_final_predictions.csv",
             "results/confusion_matrix_test_final.png"}
KEYPOINT_DIRS = ["data/raw_keypoints", "data/test_keypoints", "data/demo_keypoints"]
# 유니티 데모 화면 프로젝트: 스크립트와 설정만 올린다 (Library, Temp, Logs, UserSettings, 장면 파일은 유니티가 다시 만든다)
UNITY_DIR = "unity/HomeWorkoutViewer"
UNITY_KEEP = ("Assets/HomeWorkout/Scripts", "Assets/HomeWorkout/Editor", "Packages", "ProjectSettings")
PACKAGES = ["torch", "numpy", "pandas", "matplotlib", "opencv-python", "mediapipe", "protobuf",
            "tqdm", "viser", "pytubefix"]


def copy_file(rel, missing):
    src = ROOT / rel
    if not src.is_file():
        missing.append(rel)
        return
    dst = DST / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def copy_keypoints(rel):
    n = 0
    src_root = ROOT / rel
    if not src_root.exists():
        return n
    for class_dir in sorted(p for p in src_root.iterdir() if p.is_dir()):
        for f in sorted(class_dir.iterdir()):
            if f.suffix in (".npz", ".npy"):
                dst = DST / rel / class_dir.name / f.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst)
                n += 1
    return n


def copy_unity():
    """유니티 프로젝트에서 스크립트(.cs)와 설정 파일만 복사한다. 복사한 파일 수를 돌려준다."""
    src_root = ROOT / UNITY_DIR
    if not src_root.exists():
        return 0
    n = 0
    for sub in UNITY_KEEP:
        d = src_root / sub
        if not d.exists():
            continue
        for f in sorted(d.iterdir()):
            if f.is_file() and (sub.startswith("Assets") and f.suffix == ".cs" or not sub.startswith("Assets")):
                dst = DST / UNITY_DIR / sub / f.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst)
                n += 1
    return n


def requirements_text():
    lines = [f"# Python {platform.python_version()} (conda env: ai_ml_final)",
             "# 설치: pip install -r requirements.txt"]
    for pkg in PACKAGES:
        try:
            lines.append(f"{pkg}=={metadata.version(pkg).split('+')[0]}")  # torch 2.x+cpu -> 2.x
        except metadata.PackageNotFoundError:
            lines.append(f"# {pkg} (이 환경에 설치 안 됨)")
    return "\n".join(lines) + "\n"


def main():
    if DST.exists():
        if not MARK.exists():
            sys.exit(f"{DST} 폴더가 이미 있는데, 이 스크립트가 만든 폴더가 아니야. 이름을 바꾸거나 옮긴 다음 다시 돌려 줘.")
        shutil.rmtree(DST)
    DST.mkdir(parents=True)
    MARK.write_text(str(DST), encoding="utf-8")

    missing = []
    for rel in FILES:
        copy_file(rel, missing)
    n_kp = {rel: copy_keypoints(rel) for rel in KEYPOINT_DIRS}
    n_unity = copy_unity()
    (DST / "requirements.txt").write_text(requirements_text(), encoding="utf-8")

    videos = [p for p in DST.rglob("*") if p.suffix.lower() in (".mp4", ".mov", ".avi")]
    for v in videos:  # 가이드: 레포에는 영상을 올리지 않는다
        v.unlink()
    big = [p for p in DST.rglob("*") if p.is_file() and p.stat().st_size > MAX_MB * 1024 * 1024]
    total = sum(p.stat().st_size for p in DST.rglob("*") if p.is_file()) / 1024 / 1024
    print(f"만든 폴더: {DST}")
    for rel, n in n_kp.items():
        print(f"  {rel}: 키포인트 파일 {n}개")
    print(f"  {UNITY_DIR}: 유니티 스크립트·설정 파일 {n_unity}개")
    print(f"  전체 {total:.1f} MB")
    not_yet = [rel for rel in missing if rel in TEST_ONLY]
    missing = [rel for rel in missing if rel not in TEST_ONLY]
    if not_yet:
        print("  아직 없는 테스트 결과 (테스트는 마지막에 한 번만 재므로 그 전에는 없는 게 정상): " + ", ".join(not_yet))
    if missing:
        print("  빠진 파일 (README의 실행 순서대로 먼저 돌려):")
        for rel in missing:
            print(f"    - {rel}")
    if big:
        print(f"  ! {MAX_MB}MB가 넘는 파일이 있어서 웹 업로드가 안 돼: " + ", ".join(p.name for p in big))
    print("다음: 깃허브 레포 -> Add file -> Upload files -> 이 폴더 안의 것을 전부 끌어다 놓기 -> Commit changes")
    if sys.platform == "win32":
        os.startfile(DST)  # 탐색기로 폴더 열기


if __name__ == "__main__":
    main()
