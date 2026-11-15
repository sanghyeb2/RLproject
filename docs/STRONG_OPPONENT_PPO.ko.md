# 강한 상대 집중 PPO 실험

5번째 장기 학습 모델을 시작점으로 사용한다. 이 모델은 6쌍의 개발 평가에서 Search1500 상대 승점률이 41.7%였고, MacroMCTS@0.5초 상대는 50.0%였다. 확률적으로 행동한 학습 대국에서는 MacroMCTS 상대 승률이 더 낮았다. 이 두 상대를 집중 학습 대상으로 삼되, 상대의 절대적인 실력 순위가 확정된 것은 아니다.

## 실험 구성

- 업데이트당 Search1500 64시드쌍과 MacroMCTS@0.5초 64시드쌍을 각각 양쪽 좌석에서 진행한다. 최소 256개의 유효한 완전 대국을 모은 뒤 PPO를 한 번 업데이트한다. 무효 대국은 새 시드의 대체 쌍으로 보충한다.
- 10업데이트를 수행하고 2업데이트마다 후보와 현재 champion을 **기존 전체 6종 상대**에게 새 시드 12쌍씩 평가한다. 평가 대국은 학습에 사용하지 않는다.
- 후보는 집중 상대의 평균 승점률이 3%p 초과 개선되고 두 상대 각각 악화되지 않으며, 전체 주요 상대 평균이 악화되지 않고, 기존 개별 상대 및 TradeBuilding 보호 기준을 지킬 때만 champion이 된다. 기각된 후보는 다음 업데이트의 시작점으로 사용하지 않는다.
- 최종 홀드아웃 30시드쌍에서 시작·champion·latest 중 서로 다른 모델을 비교한다. 제출 모델은 별도의 0.1초 검증을 거쳐 선택한다.

## PowerShell 실행

기존 장기 학습 명령을 `Ctrl+C`로 종료한 다음 실행한다. 기존 출력 폴더나 5번째 체크포인트는 수정하지 않는다.

```powershell
Set-Location -LiteralPath 'C:\5학년 2학기\강화학습\project\PuertoRico_AI_Competition'
$env:PYTHONPATH = 'C:\Users\user\AppData\Local\Programs\Python\Python311\Lib\site-packages'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
& .\.venv\Scripts\python.exe -u -m tools.long_train_ppo --start-checkpoint results/long_train_ppo_from_v3_cycle1/update_005/student.pt --out-dir results/strong_opponent_ppo_from_u5 --train-pairs Search1500=64 MacroMCTS@0.5=64 --updates 10 --eval-every 2 --eval-pairs 12 --final-pairs 30 --learning-rate 1e-5 --epochs 2 --max-kl 0.03 --max-hours 168 --workers 4
```

대국 일정과 결과는 새 출력 폴더에 매 경기 저장된다. 중단 후 같은 명령을 실행하면 재개된다. `--workers` 값은 재개할 때 바꿀 수 있으나, 체크포인트·대국 구성·학습 설정을 바꾸려면 새 출력 폴더를 사용해야 한다. 병렬 부하로 시간 초과가 증가하면 `--workers 2`로 낮춘다. 이 실험은 탐색 상대가 오래 생각할 수 있는 **오프라인 학습**이며, 제출할 학생 모델의 0.1초 제한은 그대로 유지된다.

처음 두 업데이트 후 `update_002/evaluation_summary.json`과 `update_002/decision.json`에서 집중 상대별 승점률, 전체 평균, `accepted`를 확인한다. 적은 평가 시드의 점 추정은 흔들릴 수 있으므로 최종 홀드아웃까지 확인한다.

## Gain 실시간 확인

학습을 그대로 둔 채 **별도의 PowerShell 창**에서 다음 읽기 전용 명령을 실행한다.

```powershell
Set-Location -LiteralPath 'C:\5학년 2학기\강화학습\project\PuertoRico_AI_Competition'
& .\.venv\Scripts\python.exe -u -m tools.training_gain_monitor --out-dir results/strong_opponent_ppo_from_u5 --follow --interval 30
```

- `core_gain`: 같은 평가 시드와 양쪽 좌석에서 새 후보의 주요 5종 상대 평균 승점률에서 현재 champion 승점률을 뺀 값.
- `target_gain`: Search1500·MacroMCTS의 상대별 승점률 차이를 평균한 값. 각 상대의 차이도 따로 출력한다.
- 단위 `pp`는 퍼센트포인트다. `core_ci95`는 주요 상대에 대한 시드 쌍 재표집 신뢰구간이다. 신뢰구간이 0을 포함하면 실제 개선이 확정적이지 않다.
- `gain=pending`은 비교 평가가 아직 끝나지 않았다는 뜻이다. 학습 대국의 승률이나 PPO 손실을 Gain으로 대체하지 않는다. champion이 교체되면 다음 평가의 비교 기준도 바뀌므로 Gain이 매번 단조 증가할 필요는 없다.

현재 실행 중인 프로세스는 시작 당시 코드를 이미 읽었으므로 주 터미널의 새 `eval_gain` 문구는 해당 프로세스를 다시 실행한 후부터 나온다. 별도 모니터는 **재시작 없이 즉시 작동**하며 저장된 평가 결과를 읽기만 한다.
