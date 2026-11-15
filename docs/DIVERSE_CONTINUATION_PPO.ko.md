# 4종 상대 연속 PPO 학습

Search1500·MacroMCTS 집중 실험의 **2번째 PPO 업데이트에서 생성된** `update_002/student.pt`에서 별도 장기 학습을 시작한다. 그 실험의 2번째 평가 완료는 필요하지 않다. 기존 실험 폴더를 변경하지 않는다.

## 학습과 평가

| 학습 상대 | 시드 쌍/업데이트 | 양쪽 좌석 대국 |
|---|---:|---:|
| Search1500 | 12 | 24 |
| SearchLite | 8 | 16 |
| PPO | 6 | 12 |
| MacroMCTS@0.5초 | 6 | 12 |
| **합계** | **32** | **64** |

- **64판마다 PPO를 한 번 갱신한다.** 4업데이트가 256판의 1사이클이고, 80업데이트(20사이클)는 최소 5,120학습 대국이다. 대국은 매 업데이트의 새 시드와 양쪽 좌석으로 모으며, 각 경기 파일과 체크포인트를 저장하고 재실행 시 이어서 진행한다.
- 새 실험의 **5사이클마다 = 20업데이트마다(1,280학습 대국마다)** 기존과 같은 전체 6종 상대(PPO·SearchLite·Search1500·RoundSearch·MacroMCTS·TradeBuilding)에 새 시드 12쌍씩, 양쪽 좌석에서 후보와 champion을 평가한다. 평가 대국은 학습에 사용하지 않는다. 중간 평가는 20·40·60·80번째 업데이트 후 네 번이다.
- `--continue-on-reject`는 평가에서 성능이 낮게 나와도 **최신 후보의 학습 경로를 이어간다**. champion은 채택 기준을 통과한 모델로 따로 보존한다. `approx_kl > 0.03`인 불안정한 업데이트는 기존 안전장치대로 champion에서 다시 시작한다.
- 80업데이트 후 30쌍의 별도 최종 평가에서 시작·champion·latest 중 서로 다른 모델을 비교한다. 마지막 모델이 자동으로 가장 강하다는 뜻은 아니다.

## PowerShell 실행

기존 집중 실험의 2번째 PPO 체크포인트인 `update_002/student.pt`가 저장되면 기존 명령을 `Ctrl+C`로 종료할 수 있다. 기존 2번째 평가를 기다릴 필요는 없다. 같은 출력 폴더에서 두 학습 실행을 동시에 돌리지 않는다.

```powershell
Set-Location -LiteralPath 'C:\5학년 2학기\강화학습\project\PuertoRico_AI_Competition'
$source = 'results/strong_opponent_ppo_from_u5/update_002'
$env:PYTHONPATH = 'C:\Users\user\AppData\Local\Programs\Python\Python311\Lib\site-packages'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
if (Test-Path -LiteralPath "$source/student.pt") {
    & .\.venv\Scripts\python.exe -u -m tools.long_train_ppo --start-checkpoint "$source/student.pt" --out-dir results/diverse_continuation_ppo_64_from_u2 --train-pairs Search1500=12 SearchLite=8 PPO=6 MacroMCTS@0.5=6 --continue-on-reject --updates 80 --eval-every 20 --eval-pairs 12 --final-pairs 30 --learning-rate 1e-5 --epochs 2 --max-kl 0.03 --max-hours 168 --workers 4
} else {
    Write-Host '2번째 PPO 체크포인트가 아직 저장되지 않았습니다.'
}
```

새 실험의 업데이트 번호는 1부터 다시 시작한다. 1~4업데이트가 첫 256판 사이클이고, **20번째 업데이트(5사이클) 후 첫 비교 평가**가 나온다. 동일한 명령으로 재개할 수 있다. 매 평가의 `eval_gain`은 기존 champion에 대한 같은 시드 대국의 승점률 차이다. 주 로그에 `core`와 4종 대상 상대의 `target` 및 상대별 Gain이 출력된다. `rejected`가 표시돼도 `--continue-on-reject`가 지정된 이 실험에서는 `latest_checkpoint`가 새 후보를 가리키며 다음 업데이트가 이어진다.

기존 평가가 끝나기 전에 이미 새 실험을 시작했다면 그대로 사용해도 된다. 새 출력 폴더에 저장된 완료 대국은 지우지 않는다. 이 문서의 실행 명령으로 재개하면 저장된 대국을 재사용한다.

실행 중인 프로세스와 별도의 PowerShell에서 읽기 전용 Gain 모니터를 켤 수 있다.

```powershell
Set-Location -LiteralPath 'C:\5학년 2학기\강화학습\project\PuertoRico_AI_Competition'
& .\.venv\Scripts\python.exe -u -m tools.training_gain_monitor --out-dir results/diverse_continuation_ppo_64_from_u2 --follow --interval 30
```

평가 완료 전에는 `gain=pending`이 정상이다. `core_gain`과 `target_gain`의 `pp` 단위는 승점률의 퍼센트포인트 차이다. 다른 시드의 학습 승률이나 PPO 손실을 Gain으로 해석하지 않는다.
