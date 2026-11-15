# 과거 PPO 체크포인트 리그 학습

## 구성

기존 `diverse_continuation_ppo_64_from_u2`의 20번째 PPO 모델에서 별도 실험을 시작한다. 기존 실험 결과는 수정하지 않는다.

| 학습 상대 | 시드 쌍/업데이트 | 양쪽 좌석 대국 |
|---|---:|---:|
| Search1500 | 12 | 24 |
| SearchLite | 8 | 16 |
| 기본 PPO | 6 | 12 |
| MacroMCTS@0.5초 | 6 | 12 |
| 간격을 둔 과거 PPO | 6 | 12 |
| **합계** | **38** | **76** |

- 과거 모델의 초기 풀은 기존 실험의 5·10·15번째 PPO 체크포인트다. 새 실험에서도 5업데이트 간격으로 저장된 체크포인트를 풀에 추가하되, 현재 업데이트보다 최소 5업데이트 이전 모델만 넣는다.
- 업데이트마다 과거 풀에서 무작위로 6개 시드 쌍의 상대를 고른다. 풀이 6개 이하이면 각 모델을 최소 한 쌍씩 사용한다. 한 쌍은 같은 시드에서 선공·후공을 모두 치른다. 선택된 상대와 시드는 대국 전에 `train_schedule.json`에 저장되어 재개해도 바뀌지 않는다.
- 학생 PPO가 직접 둔 행동만 PPO 학습에 사용한다. 과거 PPO는 가중치가 고정된 상대다. 76판 수집 후 PPO를 한 번 갱신한다. 4업데이트가 304학습 대국의 1사이클이다.
- 20업데이트마다 기존 6종 상대에 대해 후보와 champion을 비교한다. 첫 평가는 새 실험에서 1,520학습 대국 뒤다. 평가 대국은 학습에 사용하지 않는다. 80업데이트는 최소 6,080학습 대국이며, 유효하지 않은 경기의 대체 경기는 추가될 수 있다.
- `--continue-on-reject`는 평가에서 후보가 채택되지 않아도 최신 후보의 학습을 계속한다. champion은 별도로 보존한다. 이 리그가 성능 향상을 보장하는 것은 아니므로 `eval_gain`과 상대별 성적을 확인한다.

## PowerShell 실행

현재 실행 중인 학습을 종료한 뒤 새 실험을 시작한다. 이미 저장된 기존 체크포인트는 그대로 남는다. 아래 시작점은 기존 실험의 20번째 모델이므로, 그 이후 진행된 기존 실험 업데이트는 새 실험에 포함되지 않는다.

```powershell
Set-Location -LiteralPath 'C:\5학년 2학기\강화학습\project\PuertoRico_AI_Competition'
$env:PYTHONPATH = 'C:\Users\user\AppData\Local\Programs\Python\Python311\Lib\site-packages'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$base = 'results/diverse_continuation_ppo_64_from_u2'
$start = "$base/update_020/student.pt"
$past = @("$base/update_005/student.pt", "$base/update_010/student.pt", "$base/update_015/student.pt")
if (-not (Test-Path -LiteralPath $start) -or ($past | Where-Object { -not (Test-Path -LiteralPath $_) })) { throw '시작 또는 과거 PPO 체크포인트가 없습니다.' }
& .\.venv\Scripts\python.exe -u -m tools.long_train_ppo --start-checkpoint $start --out-dir results/past_ppo_league_from_u20 --train-pairs Search1500=12 SearchLite=8 PPO=6 MacroMCTS@0.5=6 --past-pairs 6 --past-checkpoints $past --continue-on-reject --updates 80 --eval-every 20 --eval-pairs 12 --final-pairs 30 --learning-rate 1e-5 --epochs 2 --max-kl 0.03 --max-hours 168 --workers 4
```

같은 명령을 다시 실행하면 저장된 일정과 대국부터 재개한다. `--max-hours 168` 이후 멈춘 경우에도 같다. 새 실험의 `results/past_ppo_league_from_u20` 폴더에서 `update_*/train_schedule.json`, `update_*/decision.json`, `progress.json`을 확인할 수 있다.
