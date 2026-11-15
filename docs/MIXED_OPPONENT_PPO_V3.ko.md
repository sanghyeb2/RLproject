# 다상대 PPO v3 실행 안내

v3는 기존 v2 결과를 수정하지 않고 `cycle_003/student.pt`에서 새 학습을 시작한다. 제출 에이전트는 여전히 PPO 신경망 하나이며, 오래 탐색하는 상대는 오프라인 학습·평가에만 사용한다.

## 한 주기

- **학습 48판:** PPO, SearchLite, Search1500, RoundSearch@0.5초, MacroMCTS@0.5초와 각각 4시드 × 양쪽 좌석(40판), TradeBuilding 2시드 × 양쪽 좌석(4판), 과거 학생 Cycle1·Cycle2 각 1시드 × 양쪽 좌석(4판).
- 학생은 행동을 자신의 정책에서 샘플링한다. 자신의 관측·합법 행동·행동·당시 로그확률·가치 예측·최종 승패를 저장하고, 완료된 유효 대국만 GAE/PPO에 넣는다. 상대의 행동을 모방하지 않는다.
- 학습률 `1e-5`, 2 epoch, 배치 256이다. v2의 `3e-5`, 4 epoch보다 한 주기 업데이트를 작게 설정했다. KL은 로그에 표시하지만 현재 자동 조기 종료 조건은 아니다.
- **평가 96판:** 후보와 현재 최고 모델을 PPO, SearchLite, Search1500, RoundSearch@0.5초, MacroMCTS@0.5초, TradeBuilding에 같은 새 시드 4개와 양쪽 좌석으로 각각 대결시킨다. 평가 대국은 학습에 들어가지 않는다.
- 5개 주요 상대의 균등 평균 승점률이 최고 모델보다 0.02 초과 높고, 어느 주요 상대와 TradeBuilding에서도 0.25를 초과해 떨어지지 않으며, 오류 대국이 없을 때만 최고 모델을 교체한다. 이것은 소표본 개발 기준이다. `core_paired_ci95`는 시드 쌍의 차이에 대한 부트스트랩 구간이다. 최종 일반화 판정에는 별도 새 시드가 필요하다.
- 채택되지 않은 후보도 다음 주기의 학습 시작점(`latest`)으로 유지한다. 주요 상대 평균이 최고 모델보다 0.15 넘게 낮은 평가가 두 주기 연속이면 최고 모델로 되돌린다.

## PowerShell 실행

```powershell
Set-Location -LiteralPath 'C:\5학년 2학기\강화학습\project\PuertoRico_AI_Competition'
$env:PYTHONPATH = 'C:\Users\user\AppData\Local\Programs\Python\Python311\Lib\site-packages'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
& .\.venv\Scripts\python.exe -u -m tools.learn_from_opponents_v3 --cycles 3 --core-pairs 4 --trade-pairs 2 --past-pairs 2 --eval-pairs 4 --learning-rate 1e-5 --epochs 2 --max-hours 12
```

기본 출력은 `results/mixed_opponent_ppo_v3/`이다. 경기마다 `.json`과 학습 경기의 `.npz`를 저장한다. 중단되거나 `--max-hours`에 도달하면 같은 명령을 다시 실행해 이어간다. `progress.json`의 `latest_checkpoint`는 다음 학습의 출발점, `champion_checkpoint`는 개발 평가에서 채택된 모델이다. 같은 폴더에서 학습 설정을 변경하면 오류가 나므로 새 실험에는 새 `--out-dir`를 사용한다.

기존 기록의 경기 시간으로 보면 탐색기 상대 학습과 후보·최고 모델 평가는 주기당 약 1~2시간 이상 걸릴 수 있다. 실행 시간은 컴퓨터와 게임 길이에 따라 달라진다. 이 실행은 3주기 후 종료하며, 자동으로 무한 반복하지 않는다.

## 확인한 것과 남은 것

- 일정 48/96판, 시드 분리, 평가 결과 저장·재개를 자동 테스트했다.
- 모든 상대 클래스를 생성했고, 3주기 모델과 TradeBuilding의 실제 학습용 대국 1판을 유효하게 기록했다.
- 전체 v3 학습과 평가 성능, 공식 0.1초 제출 검증은 아직 실행하지 않았다.
- v3의 모델 선택에 사용한 평가 시드는 최종 홀드아웃으로 재사용하지 않는다. 완료 후 새 시드에서 원래 PPO·v2 세 주기·v3 후보를 같은 조건으로 다시 비교한다.
