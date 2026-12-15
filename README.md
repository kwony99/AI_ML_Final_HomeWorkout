# 홈트 동작 분류 (Squat · Lunge · Jumping Jack)

인공지능과머신러닝 01분반 기말 프로젝트 · 박권희 (20224284)

폰으로 찍은 운동 영상에서 MediaPipe 3D 관절 좌표(관절 33개 × x, y, z)를 뽑고, PyTorch로 지금 하는 홈트 동작을 분류한다.
교수님 베이스라인 MLP에서 시작해서, 촬영 세션 단위 검증으로 문제를 하나씩 찾아 고쳤고, 최종 모델은 1D CNN이다.

| 클래스 | 정의 |
|---|---|
| `squat` | 제자리에서 두 무릎을 같이 굽혀 앉았다가 일어나기 |
| `lunge` | 한 발 앞으로 내디뎌 앉았다가 돌아오기 (좌우 번갈아) |
| `jumping_jack` | 뛰면서 팔은 머리 위로, 다리는 옆으로 벌렸다 모으기 |

## 1. 설치

- Python 3.10 (conda 환경 `ai_ml_final`)
- `pip install -r requirements.txt`
- 데모 화면(제출한 데모 영상): Unity 6000.3.28f1 (Unity 6.3). `unity/HomeWorkoutViewer`를 Unity Hub에서 연다. 추가로 설치할 유니티 패키지는 없다.
- OpenCV 판 데모(p9)를 H.264로 저장하려면 ffmpeg가 필요하다 (없으면 OpenCV 기본 코덱으로 저장).

## 2. 데이터

- 학습·검증: 내가 찍은 촬영 세션 3개(s1, s2, s3) × 동작 3개 × 각도 2개(정면 0°, 45°) = 18개 + 과제 3 스쿼트 영상 1개(s0) = 19개.
  세션마다 장소·옷·팔 자세를 바꿨다 (s1 손 허리, s2 내려갈 때 팔 앞으로, s3 두 손 가슴 앞).
- 테스트: tA(새 장소·새 옷, 0°·45°·90°) 9개, tB(다른 사람, 45°) 3개. 학습·검증·모델 선택에 쓰지 않고 맨 마지막에 한 번만 잰다.
- 데모: 세 동작을 이어서 한 영상 1개 (`mixed_tA_45`). 데모 영상에는 이 영상과 테스트 영상 5개의 일부를 이어 붙였다.
- 영상마다 상태(사람 잡힘 비율, fps, 길이, 잘라낸 정지 구간, 창 수)는 `results/data_summary.csv`에 있다.

## 3. 폴더

```
├─ README.md
├─ requirements.txt
├─ make_github_folder.py          # 깃허브에 올릴 파일만 모으는 스크립트
├─ docs/experiment_log.md         # 실험 기록 (진단 → 바꾼 것 하나 → 결과 → 해석)
├─ scripts/
│  ├─ p1_create_raw_keypoints.py  # (교수님) 유튜브 영상 → 키포인트
│  ├─ p1_local_extract.py         # 내 폰 영상 → 키포인트 (+ 프레임 시각, 2D 좌표)
│  ├─ p1_2_post_processing.py     # (교수님) 바닥 높이 보정
│  ├─ p2_create_dataset.py        # (교수님) 30프레임 창, 영상 단위 train/val 나누기
│  ├─ p3_train_mlp.py             # (교수님) 베이스라인 MLP 학습
│  ├─ p4_predict.py               # (교수님) 영상 하나 예측 + viser로 보기
│  ├─ p5_evaluate.py              # 베이스라인 평가 → results/ (--test는 마지막에 한 번만)
│  ├─ p6_data_summary.py          # 영상별 데이터 확인표 → results/data_summary.csv
│  ├─ p7_session_cv.py            # 세션 단위 교차 검증 (모든 실험)
│  ├─ p7b_error_analysis.py       # 틀린 창 분석 (어디서, 어떤 관절 때문에 틀리나)
│  ├─ p7c_fps_check.py            # 추가 확인: 검증 영상이 24·60fps일 때 30fps 맞추기가 필요한가
│  ├─ p8_train_final.py           # 최종 모델 학습 (--test는 마지막에 한 번만)
│  ├─ p9_demo.py                  # OpenCV 판 데모 영상 (학습에 안 쓴 영상 6개를 이어 붙임, 원본 영상 필요)
│  └─ p10_unity_export.py         # 유니티 데모 화면용 내보내기 (3D 관절·예측 CSV, 영상이 있으면 프레임 그림)
├─ utils/
│  ├─ motion_data.py              # 전처리 (빈 곳 채우기, 30fps 맞추기, 정지 구간 자르기, 몸 정면으로 돌리기)
│  ├─ models.py                   # 1D CNN
│  ├─ video_io.py                 # 영상 읽기 (폰 영상의 회전 정보 적용)
│  └─ viser_test.py
├─ data/
│  ├─ raw_keypoints/<클래스>/*.npz    # 학습·검증용 키포인트
│  ├─ test_keypoints/<클래스>/*.npz   # 테스트용 키포인트 (학습에 안 씀)
│  ├─ demo_keypoints/mixed/*.npz      # 데모 영상 키포인트
│  ├─ demo_labels/mixed_tA_45.csv     # 데모 연속 영상의 정답 구간 (영상을 보고 직접 표시)
│  └─ dataset/labels.json
├─ unity/HomeWorkoutViewer/      # 유니티 데모 화면 프로젝트 (Unity 6000.3.28f1, 스크립트와 설정만)
├─ checkpoints/  (best_mlp.pth = 베이스라인, final_cnn.pth + final_config.json = 최종 모델)
└─ results/      (그림, 실험 숫자, 데모 프레임별 예측)
```

영상은 얼굴이 나오는 개인정보이고, 과제 가이드도 레포에 영상을 올리지 않게 되어 있어서 올리지 않았다 (데모 영상은 E-class에만 제출). 키포인트가 있어서 학습·실험·테스트는 **p2부터 바로 다시 돌릴 수 있다.**
데모 화면의 왼쪽 원본 영상만은 영상이 있어야 나온다. 영상이 없으면 p9는 mp4를 만들지 않고 키포인트로 같은 프레임별 예측(`results/demo_final_frames.csv`)을 다시 만들며, p10은 프레임 그림 없이 CSV만 만든다 (유니티는 3D와 예측만 보여 준다). `results/unity`는 p10이 다시 만들므로 레포에 없다.

## 4. 실행 순서

```bash
# 0) (영상이 있을 때만) 영상 → 키포인트
python scripts/p1_local_extract.py

# 1) 베이스라인 (교수님 코드). p2는 data/raw_keypoints를 바로 읽으므로 p1_2(바닥 높이 보정)는 쓰지 않았다.
python scripts/p2_create_dataset.py
python scripts/p3_train_mlp.py
python scripts/p5_evaluate.py

# 2) 데이터 확인표와 실험 (세션 단위 교차 검증, 약 10분)
python scripts/p6_data_summary.py
python scripts/p7_session_cv.py --conditions base yaw yaw+noarm yaw+noarm+cnn yaw+noarm+cnn+cos yaw+noarm+cnn+cos+w60 clean+yaw+noarm+cnn+cos+w60
python scripts/p7b_error_analysis.py --condition yaw+noarm+cos --val s2   # 실험 5의 진단
python scripts/p7c_fps_check.py    # 추가 확인 (모델을 정한 뒤): 검증 영상이 24·60fps일 때, 약 2분

# 3) 최종 모델 학습과 데모
python scripts/p8_train_final.py
python scripts/p9_demo.py         # OpenCV 판 데모. 원본 영상이 없으면 프레임별 예측 csv만 다시 만든다
python scripts/p10_unity_export.py  # 유니티 데모 화면용 → results/unity/ (p9 기록과 프레임마다 대조)

# 3-1) 유니티 데모 화면 (Unity 6000.3.28f1)
#   Unity Hub → Add → Add project from disk → unity/HomeWorkoutViewer
#   위쪽 메뉴 HomeWorkout → 1. 장면 만들기 → ▶ 재생 (Space 재생/정지, N/P 다음/앞 클립, 우클릭 드래그 회전)
#   위쪽 메뉴 HomeWorkout → 2. 데모 MP4 녹화 → results/demo_unity.mp4 (1920x1080, 30fps, 2분 10초)

# 4) 테스트 (모델을 더 고치지 않을 때, 맨 마지막에 한 번만)
python scripts/p5_evaluate.py --test     # 베이스라인
python scripts/p8_train_final.py --test  # 최종 모델
```

- 학습·검증·테스트는 모두 **영상 단위**로 나눈다. 한 영상에서 자른 창이 양쪽에 들어가면 거의 같은 장면을 맞히는 셈이라 정확도가 부풀려진다.
- 실험은 **세션 단위**로 잰다. s1, s2, s3 중 하나를 통째로 검증에 두고 나머지로 학습하는 것을 세 번 하고, 시드 3개로 반복한다. 시드마다 세 접기의 평균을 내고, 그 셋의 평균 ± 표준편차(시드 사이 차이)를 적는다. 점수는 마지막 에포크 값이다.
- 시드를 고정했지만, PyTorch 버전이나 CPU에 따라 소수점 자리가 조금 다를 수 있다.

## 5. 베이스라인 결과 (교수님 코드 그대로)

<!-- RESULTS_START -->
**데이터 (영상 개수)**

| 클래스 | 학습·검증 (raw_keypoints) | 테스트 (test_keypoints) |
|---|---|---|
| jumping_jack | 6 | 4 |
| lunge | 6 | 4 |
| squat | 7 | 4 |

**정확도** (30프레임 창 기준, 영상 단위는 창 확률 평균)

| 구분 | 정확도 |
|---|---|
| 학습 (train) | 100% |
| 검증 (val) | 93% |
| 테스트 (창) | 82% |
| 테스트 (영상 12개) | 10/12 = 83% |

![accuracy](results/accuracy.png)

![confusion matrix](results/confusion_matrix.png)

**테스트 영상별 예측**

| 파일 | 정답 | 예측 | 창 정확도 |
|---|---|---|---|
| jumping_jack/jumping_jack_tA_00.npz | jumping_jack | jumping_jack | 98% |
| jumping_jack/jumping_jack_tA_45.npz | jumping_jack | jumping_jack | 100% |
| jumping_jack/jumping_jack_tA_90.npz | jumping_jack | squat | 0% |
| jumping_jack/jumping_jack_tB_45.npz | jumping_jack | jumping_jack | 100% |
| lunge/lunge_tA_00.npz | lunge | lunge | 74% |
| lunge/lunge_tA_45.npz | lunge | lunge | 79% |
| lunge/lunge_tA_90.npz | lunge | squat | 34% |
| lunge/lunge_tB_45.npz | lunge | lunge | 100% |
| squat/squat_tA_00.npz | squat | squat | 98% |
| squat/squat_tA_45.npz | squat | squat | 100% |
| squat/squat_tA_90.npz | squat | squat | 100% |
| squat/squat_tB_45.npz | squat | squat | 98% |
<!-- RESULTS_END -->

검증 영상 3개(jumping_jack_s2_45, lunge_s2_00, squat_s3_45)와 같은 세션의 다른 영상이 학습에 들어 있어서, 이 점수는 처음 보는 환경에서의 실력보다 좋게 나온다. 그래서 아래 실험은 세션 단위로 쟀다.

## 6. 실험 (세션 단위 검증, 마지막 에포크, 시드 3개 평균 ± 표준편차)

| 실험 | 진단 | 바꾼 것 | 정확도 |
|---|---|---|---|
| 0 | - | 베이스라인 (MLP, 1초 창) | 77.3% ± 1.3% |
| 1 | 모델이 카메라 각도를 배움 | 창마다 몸을 정면으로 돌림 | 83.4% ± 1.6% |
| 2 | 팔 자세(세션마다 다름)로 동작을 고름 | 팔 관절 10개를 뺌 | 88.7% ± 0.8% |
| 3 | 팔 없이 점핑잭 리듬을 못 잡음 | 모델 MLP → 1D CNN | 88.9% ± 3.2% |
| 4 | 에포크마다 점수가 크게 흔들림 | 학습률을 코사인으로 줄임 | 90.4% ± 0.5% (MLP 90.5% ± 0.4%) |
| 5 | 천천히 할 때 동작 사이 1초 창은 서 있는 모습뿐 | 창 1초 → 2초 | **99.0% ± 0.2%** (MLP 95.4% ± 0.8%) |
| 최종 | 폰마다 fps가 달라도 창이 2초가 되도록 | 30fps 맞추기·정지 구간 자르기 | **99.2% ± 0.0%** |

실험 5 설정(99.0%)에서 하나씩 빼 보기: 몸 돌리기를 빼면 97.2%, 팔을 다시 넣으면 95.8%, 학습률 줄이기를 빼면 96.6% ± 2.2%, CNN 대신 MLP면 95.4%, 창을 1초로 하면 90.4%. 다섯 가지 모두 점수를 올리는 데 필요했다.
자세한 숫자와 해석은 `docs/experiment_log.md`, 전체 결과는 `results/cv_summary.csv`, `results/cv_results.json`.

**추가 확인 (12/15, 모델을 정한 뒤 · 모델과 테스트는 그대로)**: 30fps 맞추기는 지금 데이터(거의 다 30fps)에서는 효과가 +0.2%p뿐이라, 검증 세션 영상을 다른 fps로 찍은 것처럼 바꿔서 쟀다 (`scripts/p7c_fps_check.py` → `results/fps_check.json`).

| 검증 영상 | 30fps 맞추기 없음 (실험 5 설정) | 30fps 맞추기 (최종) |
|---|---|---|
| 그대로 (약 30fps) | 99.0% ± 0.2% | 99.2% ± 0.0% |
| 24fps로 바꿈 | 99.8% ± 0.1% | 99.2% ± 0.0% |
| 60fps로 바꿈 | 93.4% ± 0.8% (s2 86.2%) | 99.2% ± 0.0% |

맞추지 않으면 60fps 영상의 60프레임 창이 1초가 되어, 실험 5에서 고친 "1초 창에는 선 모습만 담기는" 문제가 돌아온다. 그래서 최종 설정에 넣었다.

## 7. 최종 모델과 데모

- 최종 설정: 30fps 맞추기 · 앞뒤 정지 구간 자르기 → 2초(60프레임) 창, 간격 0.5초 → 몸을 정면으로 돌림 → 팔 관절을 뺀 23개 관절 × 3좌표 → 1D CNN (합성곱 2층, 파라미터 43,139개) → 3개 클래스.
- 학습: 학습 데이터 19개 영상 전부 (창 1,100개), Adam 0.001에서 코사인으로 줄임, 배치 16, 30에포크, 마지막 에포크 모델.
- 데모: 학습에 안 쓴 영상 6개를 이어 붙였다: 세 동작을 이어서 한 영상(45°), 다른 사람(tB) 3개, 옆모습(90°) 2개. 2분 10초, E-class에만 제출.
  매 순간 최근 2초를 보고 답하고, 최근 1초 동안 거의 움직이지 않으면 답하지 않는다 (STANDING STILL). 프레임별 기록은 `results/demo_final_frames.csv`.
- 제출한 데모 영상은 **유니티 화면**이다 (`unity/HomeWorkoutViewer`, 과제 3처럼 파이썬이 CSV로 내보내고 유니티가 읽어서 재생).
  - 왼쪽: 원본 영상과 2D 관절 (가려진 관절은 속이 빈 원).
  - 오른쪽: 3D 관절. 모델 입력처럼 몸을 정면으로 돌린 MediaPipe 3D 좌표이고, 가려진 관절(visibility 낮음)은 어둡게, 모델 입력에서 뺀 팔은 회색, 영상을 찍은 폰의 위치도 그린다. 몸 색은 모델의 답이다.
  - 위: 모델의 답(PREDICTION), 정답(ANSWER), CORRECT / WRONG / NO ANSWER, 클래스별 확률. 아래: 클립 전체의 정답 줄과 예측 줄, 틀린 곳. 틀린 프레임은 빨간 테두리.
  - 유니티를 쓴 까닭: 옆모습 점핑잭이 틀리는 까닭(먼 쪽 다리가 가려져 MediaPipe가 짐작함)이 3D로 돌려 보면 바로 보인다. 원래 영상만으로는 깊이 방향과 가려진 정도가 안 보인다.
  - 예측은 p9와 같은 함수로 계산하고, p10이 내보낼 때 `results/demo_final_frames.csv`와 3,795프레임을 대조한다 (확률은 소수 셋째 자리 반올림 차이까지 같다고 봄).
  - 녹화는 프레임을 하나씩 그린 뒤 바로 MP4에 넣어서(Unity 편집기의 MediaEncoder) 컴퓨터가 느려도 30fps 시간이 정확하다. 녹화본의 판정 표시(CORRECT 3,323 / WRONG 466 / NO ANSWER 6프레임)와 빨간 테두리가 프레임마다 맞는 것을 확인했다.
  - 원본 녹화(`results/demo_unity.mp4`)는 약 127MB라, 제출본은 아래 명령으로 줄였다 (약 23MB).
    `ffmpeg -i results/demo_unity.mp4 -c:v libx264 -preset veryfast -crf 25 -pix_fmt yuv420p -movflags +faststart -an results/demo_final_unity.mp4`
- OpenCV 판 데모: `python scripts/p9_demo.py` → `results/demo_final.mp4`. 같은 클립과 같은 예측을 원본 영상 위에만 그린다 (유니티 화면을 만들기 전의 데모).

## 8. 테스트 결과 (12/14, 모델을 정한 뒤 한 번만 잼)

테스트 영상 12개: tA 9개(나, 새 장소·새 옷, 0°·45°·90°) + tB 3개(다른 사람, 다른 장소, 45°). tA는 스쿼트 손 허리·런지 팔 앞으로, tB는 반대(스쿼트 팔 앞으로·런지 손 허리)로 찍었다.

| | 베이스라인 MLP (1초 창) | 최종 1D CNN (2초 창) |
|---|---|---|
| 창 정확도 | 82.1% (602/733) | **98.8% (681/689)** |
| 영상 정확도 | 10/12 | **12/12** |
| 0° / 45° / 90° (창) | 89.6% / 95.8% / 49.7% | 100% / 100% / 95.7% |
| tA / tB (창) | 77.0% / 99.4% | 98.5% / 100% |
| 크게 틀린 영상 | jumping_jack_tA_90 0% (전부 스쿼트, 확신도 0.98), lunge_tA_90 34%, lunge_tA_00 74% (17창이 점핑잭) | jumping_jack_tA_90 84% (8창이 스쿼트, 확신도 0.40~0.72) |

![baseline test confusion matrix](results/confusion_matrix.png)

![final model test confusion matrix](results/confusion_matrix_test_final.png)

- 베이스라인은 학습에 없던 90°에서 무너지고, 팔을 앞으로 뻗는 런지를 점핑잭으로 착각한다 (세션 단위 검증에서 찾은 팔 문제와 같음).
- 최종 모델은 90° 점핑잭에서만 일부 틀린다. 옆에서 보면 먼 쪽 다리가 가려지고(먼 쪽 무릎·발목 visibility 0.12·0.31), 다리를 옆으로 벌리는 움직임이 카메라 앞뒤 방향이라 MediaPipe가 짐작한 다리 벌림이 작게 잡힌다 (같은 90°라도 스쿼트·런지는 100%). 팔도 쓰지 않아서 위아래로 뛰는 모습이 스쿼트와 비슷해진다. 이때 확신도도 낮게 나온다.
- 다른 사람(tB)은 1명, 3개 영상뿐이라 "다른 사람에게도 된다"고 말하기에는 표본이 작다.
- 자세한 분석: `docs/experiment_log.md`의 "5. 테스트". 숫자: `results/test_final_metrics.json`, `results/metrics.json`.
