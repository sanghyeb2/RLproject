# 장기 다상대 PPO 본학습

기존 v2·v3의 코드와 결과를 수정하지 않는 별도 오프라인 학습이다. 기본 시작 모델은 **완료된 v3의 champion**이다. v3가 아직 진행 중이면 시작하지 않고 오류를 내므로, v3의 `results/mixed_opponent_ppo_v3/progress.json`에 `"status": "completed"`가 나온 뒤 실행한다.

## 한 업데이트와 전체 예산

| 학습 상대 | 시드 쌍 | 학생의 양쪽 좌석 대국 |
|---|---:|---:|
| PPO | 12 | 24 |
| SearchLite | 10 | 20 |
| Search1500 | 12 | 24 |
| RoundSearch@0.5초 | 12 | 24 |
| MacroMCTS@0.5초 | 12 | 24 |
| 과거 학생 모델 | 4 | 8 |
| TradeBuilding | 2 | 4 |
| **합계** | **64** | **128** |

- 현재 학생 정책을 고정한 채 **유효한 완전 대국 128판 이상**을 모은 후 PPO를 한 번 업데이트한다. 유효하지 않은 대국이 있으면 새 무작위 시드로 대체 대국을 추가한다(업데이트당 최대 10쌍).
- 학생이 실제로 둔 행동의 관측, 합법 행동, 행동, 당시 로그확률, critic 값, 최종 승패만 학습한다. 상대 행동은 모방하지 않는다. GAE의 γ=1, λ=0.95, PPO 학습률 1e-5, 2 epoch, 배치 256을 사용한다.
- 기본 총 **20업데이트 = 최소 2,560유효 학습 대국**이다. 업데이트마다 체크포인트를 보존한다. `approx_kl > 0.03`이면 해당 체크포인트에서 다음 경험을 수집하지 않고 champion으로 돌아간다. 이 임계값은 안정화용 휴리스틱이지 성능 보장은 아니다.
- 5업데이트마다 후보와 champion을 PPO·SearchLite·Search1500·RoundSearch·MacroMCTS·TradeBuilding에 **같은 새 시드 6쌍과 양쪽 좌석**으로 평가한다(144판). 주요 5상대 평균 승점률이 champion보다 0.03 초과 높고, 개별 주요 상대가 0.20 초과, TradeBuilding이 0.25 초과 악화되지 않으며, 오류 대국이 없을 때만 champion을 교체한다. 이것은 개발 평가에서의 임시 선정이다.
- 20업데이트 후 새 무작위 시드 30쌍의 **최종 홀드아웃**에서 시작 모델·champion·latest 중 서로 다른 모델을 비교한다. 최종 홀드아웃 결과는 추가 PPO 업데이트에 넣지 않는다. 제출 모델을 확정할 때 상대별 승점률, 평균 VP 차, 시드 쌍 신뢰 구간과 위반 횟수를 확인한다.

게임 시드는 시스템 난수로 새로 뽑는다. 학습 일정은 `train_schedule.json`, 개발 평가는 `eval_schedule.json`, 최종 평가는 `final_holdout/schedule.json`에 **첫 경기 전에** 저장한다. 선공·후공 한 쌍은 같은 시드를 사용하며, 일정 파일 간 시드는 중복되지 않는다. 프로그램을 다시 실행해도 저장된 일정과 경기 결과를 재사용하므로 새로운 시드가 도중에 끼어들지 않는다.

## PowerShell 실행

```powershell
Set-Location -LiteralPath 'C:\5학년 2학기\강화학습\project\PuertoRico_AI_Competition'
$env:PYTHONPATH = 'C:\Users\user\AppData\Local\Programs\Python\Python311\Lib\site-packages'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
& .\.venv\Scripts\python.exe -u -m tools.long_train_ppo --start-checkpoint v3-champion --updates 20 --eval-every 5 --eval-pairs 6 --final-pairs 30 --learning-rate 1e-5 --epochs 2 --max-kl 0.03 --max-hours 168 --workers 4
```

기본 출력 폴더는 `results/long_train_ppo/`이다. 진행 중에는 `update_001/progress.json`처럼 현재 업데이트 폴더의 진행 파일을 보고, 업데이트가 끝나면 루트 `progress.json`에서 최신 학습 모델과 champion을 확인한다. 대국마다 즉시 저장하며 같은 명령을 다시 실행하면 이어서 진행한다. `--max-hours 168`은 한 번의 실행에 최대 7일을 허용한다. 20업데이트와 최종 평가가 끝나면 자동 종료한다. 모델을 더 학습하려면 새 출력 폴더에서 이전 체크포인트를 `--start-checkpoint`로 지정해 새 실험을 시작한다.

`--workers 4`는 독립적인 학습·평가 대국을 최대 네 프로세스에서 동시에 실행한다. PPO 가중치 업데이트 자체는 각 대국 배치를 모은 뒤 한 프로세스에서 진행한다. `--workers`는 저장된 실험 설정에 포함되지 않으므로, 기존 실행을 `Ctrl+C`로 멈춘 다음 **동일한 시작 체크포인트와 출력 폴더**로 다시 실행하면서 이 옵션만 추가해도 저장된 대국 이후부터 재개된다. 같은 출력 폴더에서 두 실행을 동시에 돌리면 안 된다. 채점기의 한 수 제한과 달리 오프라인 상대 탐색은 더 긴 시간을 쓰며, 동시 실행 부하에 따라 대국의 시간 초과가 늘어날 수 있으므로 `valid`와 시간 초과를 확인한다. 제출 에이전트의 스레드 설정은 변경하지 않는다.

v3 완료 전에 시작하려면 v3와 **동시에 돌리지 말고**, 명령의 `--start-checkpoint`에 `results/mixed_opponent_ppo_v2/cycle_003/student.pt`를 명시할 수 있다. 시작 모델이 달라지는 별도 실험이므로 다른 `--out-dir`를 사용한다.

실측된 탐색기 경기 시간으로 추정하면 학습 20업데이트에 약 **35시간 이상**이 걸린다. 개발 평가와 최종 평가를 더하면 전체는 며칠 걸릴 수 있다. 장시간 실행 중 컴퓨터가 절전 상태가 되면 진행이 멈춘다.

## 검증 범위

- 무작위 학습·개발·최종 평가 시드의 분리, 선공·후공 짝, 128판 일정, 중단 후 재개, checkpoint 보존, paired 평가 집계를 자동 테스트했다.
- 짧은 실제 대국으로 0.1초 학생 행동과 기록 경로를 확인했다.
- **전체 장기 학습과 공식 채점 환경 0.1초 검증은 아직 실행하지 않았다.** 최종 checkpoint를 고른 뒤 제출 형식과 `validate_submission.py`를 별도로 확인해야 한다.
