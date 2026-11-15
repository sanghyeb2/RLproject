# 승점 차이 중간 보상 PPO 실험

## 변경한 보상

최종 승패 보상 `+1/-1`은 유지한다. 학생이 행동할 때 저장된 공개 관측에서 양쪽의 **현재 규칙상 승점**을 계산한다. 선적 칩, 건물 기본 점수, 인력이 있는 대형 건물의 현재 보너스를 포함한다. 상대의 숨겨진 농장 뽑기 순서는 사용하지 않는다.

`Φ(o) = 0.25 × tanh((내 승점 - 상대 승점) / 20)`을 각 학생 판단 시점에 계산한다. 연속 판단 사이의 중간 보상은 `Φ(o_next) - Φ(o_current)`이고, 종료 시에는 `승패 보상 - Φ(o_last)`를 준다. 현재 훈련의 `gamma=1`이므로 한 판의 중간 보상을 모두 더하면 초기 상태의 `Φ`만큼을 제외하고 원래 승패 보상과 같다. `0.25`는 실험 시작값이며 성능 개선을 보장하지 않는다. 초반에 실제 승점이 비슷하면 중간 신호가 작을 수 있다.

이 계산은 저장된 학생 관측으로 PPO를 업데이트할 때만 한다. 제출 에이전트의 행동 시간에는 영향을 주지 않는다. 옵션 `--score-shaping 0` 또는 옵션 생략 시 기존 희소 승패 보상 그대로다.

## PowerShell 실행: 28번째 모델에서 20업데이트 파일럿

기존 `past_ppo_league_from_u20` 실행을 중지한 뒤 실행한다. 새 결과 폴더를 사용하며 기존 폴더와 체크포인트는 수정하지 않는다. 현재 저장된 시작 모델은 기존 실험의 `update_028/student.pt`다. 76판마다 한 번 업데이트하고, 5업데이트마다 12시드 쌍으로 비교 평가한다. 같은 명령으로 중단 후 재개할 수 있다.

```powershell
Set-Location -LiteralPath 'C:\5학년 2학기\강화학습\project\PuertoRico_AI_Competition'
$env:PYTHONPATH = 'C:\Users\user\AppData\Local\Programs\Python\Python311\Lib\site-packages'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$base = 'results/past_ppo_league_from_u20'
$older = 'results/diverse_continuation_ppo_64_from_u2'
$past = @(
    "$older/update_005/student.pt", "$older/update_010/student.pt", "$older/update_015/student.pt",
    "$base/update_005/student.pt", "$base/update_010/student.pt", "$base/update_015/student.pt",
    "$base/update_020/student.pt", "$base/update_025/student.pt"
)
$start = "$base/update_028/student.pt"
if (-not (Test-Path -LiteralPath $start) -or @($past | Where-Object { -not (Test-Path -LiteralPath $_) }).Count) { throw '체크포인트 파일이 없습니다.' }
& .\.venv\Scripts\python.exe -u -m tools.long_train_ppo `
    --start-checkpoint $start `
    --out-dir results/score_shaping_from_past_u28 `
    --train-pairs Search1500=12 SearchLite=8 PPO=6 MacroMCTS@0.5=6 `
    --past-pairs 6 --past-checkpoints $past `
    --score-shaping 0.25 --continue-on-reject `
    --updates 20 --eval-every 5 --eval-pairs 12 --final-pairs 0 `
    --learning-rate 1e-5 --epochs 2 --max-kl 0.03 `
    --max-hours 168 --workers 4
```

첫 평가는 5업데이트, 즉 최소 380학습 대국 후다. 20업데이트는 최소 1,520학습 대국이다. `eval_gain`은 후보와 해당 실험의 champion 간 비교다. 개선을 판정할 때는 시작 체크포인트 및 별도 희소 보상 대조 실험과 동일한 평가 상대·시드 조건에서 승점률과 신뢰구간을 비교해야 한다. 보상 설계만의 효과를 엄밀히 분리하려면 동일 시작 모델과 학습 예산의 희소 보상 대조 실험을 별도 폴더에서 수행한다.
