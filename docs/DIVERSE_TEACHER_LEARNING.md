# 다양한 대국에서 학생 정책 학습

이 실험은 이전 예산 대결의 결과 `results/teacher_stage3`를 읽거나 수정하지 않는다. 별도 폴더에서 다섯 종류의 에이전트로 2인전 데이터를 만든 뒤, 제공된 2인용 PPO 네트워크를 학생의 시작점으로 사용한다. **탐색 모방(지도학습)과 학생의 자체 대국 PPO 업데이트는 서로 다른 학습 단계**이며 로그에 각각 표시된다.

## 한 주기에서 일어나는 일

1. **다양한 대국 수집:** Search1500, RoundSearch(역할 0.5초), MacroMCTS(역할 1초), 제공된 PPO, TradeBuilding의 10개 조합을 모두 경기한다. 같은 시드를 선공·후공으로 바꿔 두 번 쓴다. 이후 주기에서는 **최고 학생이 제공된 PPO와 다른 모델로 채택된 경우에만** 그 학생과 세 탐색기의 대결을 추가한다.
2. **의사결정 기록:** 각 차례의 자기 중심 관측 225개 값, 합법 행동 마스크 200개, 실제 행동, 탐색 방문 비율·라운드 평가값·기존 PPO의 행동 확률 중 해당 출처가 제공하는 정책 목표, 행동 출처, 최종 승패를 경기별 압축 파일에 저장한다. Search1500과 TradeBuilding은 선택 행동을 기록한다. 타임아웃·불법 행동·상태 변조·비정상 종료가 있는 경기의 기록은 학습에서 제외한다.
3. **정책 증류와 MC 가치 목표:** actor는 기록된 정책 목표를 따라 배우고, critic은 실제 경기의 최종 승패(+1/0/−1)를 예측한다. actor에는 탐색기 3종의 판단을 기본 가중치 1.0, 기존 PPO와 TradeBuilding의 판단을 0.25로 반영한다. critic은 유효한 대국의 다섯 에이전트와 학생의 상태를 모두 사용한다. 선생의 패배 경기 역시 버리지 않는다.
4. **TD 기반 PPO 업데이트:** 증류된 학생이 자기 자신과 대국하면서 기존 PPO 코드의 GAE(λ=0.95)와 PPO 손실로 추가 업데이트한다. 이 단계가 실제 on-policy PPO 학습이다. 주기당 기본 2,048개 의사결정을 수집한다.
5. **모델 선택:** 별도의 시드에서 새 학생을 직전 학생, Search1500, 기존 PPO, TradeBuilding과 대결시킨다. 모두 선공·후공을 바꿔 경기한다. 오류가 없고 직전 학생과의 승점률이 55%를 **초과**할 때만 새 모델을 채택한다. 다른 대진의 결과도 보고한다.
6. **최종 홀드아웃:** 모든 주기 완료 후, 학습과 모델 선택에 쓰지 않은 또 다른 시드에서 채택된 학생을 Search1500·기존 PPO·TradeBuilding과 비교한다. 이 결과는 모델 선택에 다시 쓰지 않는다.

기본 설정은 3주기, 수집 시드 2개/주기, 모델 선택 시드 10개/주기, 최종 시드 20개다. 전체를 완료하면 수집 **120~144경기**(학생 채택 여부에 따름), 모델 선택 240경기, 최종 평가 120경기, 총 **480~504경기**와 PPO 자체 대국이 진행된다. 게임당 시간이 길어 여러 번 재개할 수 있게 설계했다. 승점률이 높은 모델이 실제 대회에서 강하다는 결론은 별도 시드와 0.1초 제한을 함께 확인한 뒤에만 내린다.

## PowerShell 실행

```powershell
Set-Location 'C:\5학년 2학기\강화학습\project\PuertoRico_AI_Competition'
$env:PYTHONPATH = 'C:\Users\user\AppData\Local\Programs\Python\Python311\Lib\site-packages'
$env:OMP_NUM_THREADS = '1'; $env:MKL_NUM_THREADS = '1'; $env:OPENBLAS_NUM_THREADS = '1'
& .\.venv\Scripts\python.exe -u -m tools.learn_from_teachers --out-dir results/diverse_teacher_learning --cycles 3 --train-pairs 2 --eval-pairs 10 --final-pairs 20 --max-hours 12
```

`--max-hours`에 도달하면 현재 경기나 학습 단계를 마친 뒤 멈춘다. **같은 명령을 다시 실행하면** 완료된 경기를 건너뛴다. 출력 폴더의 `config.json`이 설정을 고정하므로 시드 수·예산·학습률을 변경할 때는 새 `--out-dir`를 사용한다. 노트북 절전 중에는 작업이 진행되지 않는다.

경기 수를 줄여 실행 흐름을 먼저 확인하려면 새 출력 폴더에서 `--cycles 1 --train-pairs 1 --eval-pairs 2 --final-pairs 2 --ppo-steps 256`을 사용한다. 이 짧은 실험의 승률은 성능 판단용이 아니다.

## 화면을 닫고 실행

```powershell
Set-Location 'C:\5학년 2학기\강화학습\project\PuertoRico_AI_Competition'
$env:PYTHONPATH = 'C:\Users\user\AppData\Local\Programs\Python\Python311\Lib\site-packages'
$env:OMP_NUM_THREADS = '1'; $env:MKL_NUM_THREADS = '1'; $env:OPENBLAS_NUM_THREADS = '1'
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
$workdir = (Get-Location).Path
$run = Start-Process -FilePath $python -ArgumentList @('-u','-m','tools.learn_from_teachers','--out-dir','results/diverse_teacher_learning','--cycles','3','--train-pairs','2','--eval-pairs','10','--final-pairs','20','--max-hours','12') -WorkingDirectory $workdir -WindowStyle Hidden -RedirectStandardOutput 'results/diverse_teacher_learning.log' -RedirectStandardError 'results/diverse_teacher_learning_error.log' -PassThru
$run.Id | Set-Content results/diverse_teacher_learning.pid
Get-Content results/diverse_teacher_learning.log -Tail 10 -Wait
```

`Get-Content -Wait` 화면은 Ctrl+C로 빠져나와도 별도 프로세스는 계속 실행된다. 같은 출력 폴더에 두 실행을 동시에 시작하면 안 된다.

## 파일과 해석

- `cycle_001/games/game_00000.npz`: 의사결정 배열. 같은 이름의 JSON에 경기 결과, 오류, 학습 사용 가능 여부가 있다.
- `cycle_001/candidate.pt`: 학생 체크포인트. `agents.ppo_agent.PpoAgent`가 바로 읽을 수 있다.
- `cycle_001/evaluation_summary.json`: 모델 선택 시드의 승점률·점수 차·오류 여부와 시드 쌍 단위 재표집 95% 구간. 시드가 한 쌍뿐이면 구간은 `null`이다.
- `cycle_001/decision.json`: 새 학생 채택 여부와 직전 모델 경로.
- `final_holdout/evaluation_summary.json`: 모델 선택에 사용하지 않은 최종 시드 결과.
- `progress.json`: 완료된 주기와 현재 최고 체크포인트. 진행 중인 주기의 `progress.json`에는 수집/평가 경기 수가 있다.

현재 코드는 **2인전 전용**이다. `candidate.pt`는 학습 재시작과 로컬 평가를 위한 `model_state` 및 메타데이터 묶음이며 제출용 `weights.pt`가 아니다. 최종 제출에는 `torch.save(model.state_dict(), weights.pt)`로 만든 순수 state_dict 한 파일(50 MB 이하), 독립적으로 로드되는 `my_agent.py`, `README.md`가 필요하다. 제출 에이전트에서는 스레드 수를 변경하지 않는다. 최종 후보를 제출 형식으로 내보낸 뒤 1스레드/0.1초 조건에서 `tools/validate_submission.py`의 마지막 줄 `Result: READY`를 확인해야 한다.
