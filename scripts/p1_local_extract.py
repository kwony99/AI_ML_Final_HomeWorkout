"""내 폰 영상(로컬 파일)에서 MediaPipe 3D 관절 좌표를 뽑는다.

교수님 p1_create_raw_keypoints.py와 같은 형식으로 저장한다.
  npz["data"] = (사람이 잡힌 프레임 수 x 33, 6) 배열, 열 = frame, landmark, x, y(위가 +), z, visibility
그래서 p2_create_dataset.py, p4_predict.py가 그대로 읽는다.

  data/raw_videos/<클래스>/*.mp4   -> data/raw_keypoints/<클래스>/<이름>.npz   (학습·검증용)
  data/test_videos/<클래스>/*.mp4  -> data/test_keypoints/<클래스>/<이름>.npz  (테스트용, 학습에 안 씀)
  data/demo_videos/<폴더>/*.mp4    -> data/demo_keypoints/<폴더>/<이름>.npz    (데모용 연속 영상, 학습에 안 씀)

교수님 형식에 더해서 아래도 같이 저장한다 (기존 코드는 "data"만 읽으니 영향 없음).
  data_2d  : 화면 기준 2D 좌표 (같은 행 순서, x·y는 0~1, y는 아래가 +) -> 데모 영상에 관절을 그릴 때 씀
  t_ms     : 프레임마다 영상 속 시각(밀리초) -> 폰 영상의 fps가 조금씩 흔들려도 시간을 정확히 맞출 때 씀
  fps, n_frames, width, height

  rotation : 영상 파일의 회전 정보대로 프레임을 돌린 각도 (0이면 돌리지 않음). utils/video_io.py 참고.

MediaPipe 설정은 교수님 코드와 같다 (model_complexity=2, smooth_landmarks=True, 신뢰도 0.5).
이미 npz가 있는 영상은 건너뛴다 (다시 뽑으려면 --force).
사용: python scripts/p1_local_extract.py
      python scripts/p1_local_extract.py --force --only _tB_     (이름에 _tB_가 들어간 영상만 다시 뽑기)
"""
import argparse
from pathlib import Path

import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
PAIRS = [
    (ROOT / "data" / "raw_videos", ROOT / "data" / "raw_keypoints"),
    (ROOT / "data" / "test_videos", ROOT / "data" / "test_keypoints"),
    (ROOT / "data" / "demo_videos", ROOT / "data" / "demo_keypoints"),
]
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".m4v", ".mkv"}


def find_jobs(pairs=PAIRS, force=False, only=None):
    """(영상 경로, 저장할 npz 경로) 목록. 클래스 폴더 이름을 그대로 라벨 폴더로 쓴다.
    only를 주면 파일 이름에 그 글자가 들어간 영상만 고른다."""
    jobs = []
    for video_root, out_root in pairs:
        if not video_root.exists():
            continue
        for class_dir in sorted(p for p in video_root.iterdir() if p.is_dir()):
            for video in sorted(class_dir.iterdir()):
                if video.suffix.lower() not in VIDEO_EXTS:
                    continue
                if only and only not in video.name:
                    continue
                out = out_root / class_dir.name / f"{video.stem}.npz"
                if out.exists() and not force:
                    print(f"[건너뜀] 이미 있음: {out.relative_to(out_root.parent.parent)}")
                    continue
                jobs.append((video, out))
    return jobs


def extract(video_path):
    """영상 하나 -> dict(data, data_2d, t_ms, fps, n_frames, width, height, detected)."""
    import cv2
    import mediapipe as mp

    from utils.video_io import open_video, read_frame

    # 영상마다 새로 만든다 (이전 영상의 추적 상태가 다음 영상으로 넘어가지 않게)
    pose = mp.solutions.pose.Pose(
        static_image_mode=False, model_complexity=2, smooth_landmarks=True,
        enable_segmentation=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    cap, rotation = open_video(video_path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    rows, rows_2d, t_ms = [], [], []
    frame_idx, detected, width, height = 0, 0, 0, 0
    while True:
        ok, frame = read_frame(cap, rotation)
        if not ok:
            break
        t_ms.append(float(cap.get(cv2.CAP_PROP_POS_MSEC)))  # 방금 읽은 프레임의 시각
        height, width = frame.shape[:2]                      # 회전이 적용된 실제 화면 크기
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.pose_world_landmarks and res.pose_landmarks:
            detected += 1
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                # y를 뒤집어 위가 + (교수님 p1과 같음)
                rows.append((frame_idx, i, lm.x, -lm.y, lm.z, lm.visibility))
            for i, lm in enumerate(res.pose_landmarks.landmark):
                rows_2d.append((frame_idx, i, lm.x, lm.y, lm.z, lm.visibility))
        frame_idx += 1
        if frame_idx % 150 == 0:
            print(f"     {frame_idx}/{total} 프레임")
    cap.release()
    pose.close()
    return {
        "data": np.asarray(rows, dtype=np.float64).reshape(-1, 6),
        "data_2d": np.asarray(rows_2d, dtype=np.float64).reshape(-1, 6),
        "t_ms": np.asarray(t_ms, dtype=np.float64),
        "fps": fps, "n_frames": frame_idx, "width": width, "height": height, "detected": detected,
        "rotation": rotation,
    }


def main(argv=None, extract_fn=extract):
    ap = argparse.ArgumentParser(description="내 영상에서 MediaPipe 3D 키포인트 뽑기")
    ap.add_argument("--force", action="store_true", help="이미 있는 npz도 다시 뽑기")
    ap.add_argument("--only", default=None, help="파일 이름에 이 글자가 들어간 영상만 (예: _tB_)")
    args = ap.parse_args(argv)

    jobs = find_jobs(force=args.force, only=args.only)
    if not jobs:
        print("새로 뽑을 영상이 없어. data/raw_videos/<클래스>/, data/test_videos/<클래스>/ 에 영상을 넣었는지 확인해.")
        return
    for k, (video, out) in enumerate(jobs, 1):
        print(f"[{k}/{len(jobs)}] {video.parent.parent.name}/{video.parent.name}/{video.name} 처리 중...")
        r = extract_fn(video)
        n_frames, detected, fps = r["n_frames"], r["detected"], r["fps"]
        if n_frames == 0:
            print("   ! 영상을 못 읽었어 (코덱 문제일 수 있음). mp4(H.264)로 바꿔서 다시 넣어 줘.")
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, data=r["data"], data_2d=r["data_2d"], t_ms=r["t_ms"], fps=fps, n_frames=n_frames,
                 width=r["width"], height=r["height"], rotation=r.get("rotation", 0))
        ratio = detected / n_frames
        print(f"   -> {out.parent.parent.name}/{out.parent.name}/{out.name}  "
              f"(프레임 {n_frames}개 중 사람 잡힘 {detected}개 = {ratio:.0%}, {fps:.0f}fps, "
              f"{r['width']}x{r['height']}, {n_frames / max(fps, 1e-6):.1f}초)")
        if r.get("rotation"):
            print(f"   (영상 파일의 회전 정보대로 {r['rotation']}도 돌려서 처리했어)")
        if r["width"] > r["height"]:
            print("   ! 화면이 가로야. 사람이 옆으로 누워 보이면 키포인트가 틀어져. 폰을 세로로 찍었는지 확인해.")
        if ratio < 0.8:
            print("   ! 사람이 잘 안 잡혔어. 머리부터 발까지 다 나오게, 밝은 곳에서 다시 찍는 게 좋아.")
        if detected < 30:
            print("   ! 사람이 잡힌 프레임이 30개보다 적어서 30프레임 창을 만들 수 없어.")
        if fps > 40:
            print("   ! fps가 높아 (60fps로 찍힌 듯). 폰 카메라를 30fps로 바꿔서 찍는 게 좋아.")
    print("끝. 다음: python scripts/p2_create_dataset.py")


if __name__ == "__main__":
    main()
