"""영상 읽기: 폰 영상의 회전 정보를 직접 적용한다.

어떤 폰은 세로로 찍어도 파일에는 가로(예: 1920x1080)로 저장하고 "보여 줄 때 90도 돌려라"는 정보만 붙인다.
OpenCV는 버전·환경에 따라 이 정보를 적용하기도 하고 안 하기도 한다. 안 하면 사람이 옆으로 누운 그림이
MediaPipe에 들어가서, 위아래 방향이 틀린 3D 좌표가 나온다 (tB 영상에서 실제로 생긴 문제).
그래서 자동 회전을 끄고, 회전 정보를 읽어서 직접 돌린다. 자동 회전을 끌 수 없는 환경이면 자동 회전을 믿는다.
"""
import cv2

_CODES = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def open_video(path):
    """-> (cap, rotation): rotation은 직접 돌릴 각도 (0, 90, 180, 270)."""
    cap = cv2.VideoCapture(str(path))
    rotation = 0
    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO") and hasattr(cv2, "CAP_PROP_ORIENTATION_META"):
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        if cap.get(cv2.CAP_PROP_ORIENTATION_AUTO) == 0:  # 자동 회전이 꺼졌을 때만 직접 돌린다 (두 번 돌지 않게)
            rotation = int(round(cap.get(cv2.CAP_PROP_ORIENTATION_META))) % 360
    return cap, rotation


def read_frame(cap, rotation):
    ok, frame = cap.read()
    if ok and rotation in _CODES:
        frame = cv2.rotate(frame, _CODES[rotation])
    return ok, frame
