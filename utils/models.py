"""교수님 MLP와 비교할 모델.

ActionCNN (1D CNN, 시간 축 합성곱)
  왜: MLP는 30프레임 x 관절 좌표를 한 줄로 펴서 본다. 그래서 같은 움직임이라도 창 안에서 몇 번째 프레임에
      나오느냐에 따라 다른 가중치를 거쳐야 하고, "점프하는 리듬"처럼 짧은 움직임 패턴을 따로 배우기 어렵다.
  어떻게: 시간 축으로 길이 5(약 0.17초)짜리 필터를 밀면서 짧은 움직임 패턴을 찾고(합성곱 2층),
      창 전체에서 평균을 내서(global average pooling) "그 패턴이 창 어디에서든 나왔는가"를 본다.
  입력: (배치, 30프레임, 특징 수)  -- MLP와 같은 모양. 출력: 클래스별 점수.
"""
import torch.nn as nn


class ActionCNN(nn.Module):
    def __init__(self, n_features=99, num_classes=3, channels=64, kernel=5):
        super().__init__()
        pad = kernel // 2
        self.features = nn.Sequential(
            nn.Conv1d(n_features, channels, kernel, padding=pad),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel, padding=pad),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
        )
        self.head = nn.Linear(channels, num_classes)

    def forward(self, x):
        # x: (B, T, F) -> (B, F, T): Conv1d는 (배치, 채널, 시간) 순서를 받는다
        h = self.features(x.transpose(1, 2))
        return self.head(h.mean(dim=2))
