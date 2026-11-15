# 3단계: 탐색 방식 경쟁

목적은 **오프라인 선생 탐색기**를 고르는 것이다. 여기의 0.5~2.5초 탐색기는 제출용 0.1초 에이전트가 아니다.

## 비교 대상

- **Search1500**: 저장소의 기존 알파베타 탐색기. 역할과 일반 행동 모두 기존 기본 예산을 쓴다.
- **RoundSearch**: 역할 후보마다 같은 숨은 농장 순서에서 현재 라운드 끝까지 진행한다. 상대의 다음 역할 선택을 짧게 평가하고, 여러 가능한 농장 순서의 결과를 평균한다. 일반 행동은 Search1500을 쓴다.
- **MacroMCTS**: 개별 기본 행동 대신 역할 선택을 트리의 분기로 삼는다. 역할 단계는 휴리스틱 정책으로 진행하고, 상대 역할 선택은 상대가 유리한 방향으로 탐색한다. 매 시뮬레이션에서 가능한 숨은 농장 순서를 새로 뽑는다. 일반 행동은 Search1500을 쓴다.
- **SearchTimed**: 기존 Search1500 탐색에 RoundSearch/MacroMCTS와 같은 역할 선택 시간 예산을 부여한 대조군이다. 시간만 늘린 효과를 분리한다.

두 단계 모두 같은 시드에서 선공과 후공을 바꾼 **2경기 한 쌍**으로 치른다. 승리 1, 무승부 0.5, 패배 0으로 평가한다. 타임아웃·불법 행동·상태 변조·비정상 종료가 있는 경기는 유효한 성능 근거로 쓰지 않는다.

## PowerShell에서 전체 실험 실행

PowerShell을 어느 폴더에서 열었든 다음을 그대로 실행한다. 첫 줄이 프로젝트 폴더로 이동한다.

```powershell
Set-Location 'C:\5학년 2학기\강화학습\project\PuertoRico_AI_Competition'
$env:PYTHONPATH = 'C:\Users\user\AppData\Local\Programs\Python\Python311\Lib\site-packages'
$env:OMP_NUM_THREADS = '1'; $env:MKL_NUM_THREADS = '1'; $env:OPENBLAS_NUM_THREADS = '1'
& .\.venv\Scripts\python.exe -u -m tools.teacher_competition --mode all --out-dir results/teacher_stage3 --budgets 0.5,1,2.5 --pairs 5 --seed 41000 --final-pairs 30 --final-seed 51000 --max-hours 12
```

이 환경의 가상환경에는 PyTorch가 없고 시스템 Python 경로에 설치되어 있어 `PYTHONPATH`를 지정한다. 다른 PC에서 가상환경에 PyTorch가 설치되어 있으면 첫 줄은 필요 없다.

1. **개발 시드 41000~41004**: 각 예산에서 RoundSearch/MacroMCTS를 Search1500 및 같은 시간의 SearchTimed와 비교한다. 3개 예산 × 4개 대진 × 5개 시드 × 2개 자리 = **120경기**다.
2. 개발 시드 결과로 각 탐색기의 예산을 고른다. 두 대조군 상대의 평균 승점, 평균 점수 차, 더 짧은 예산 순으로 결정한다. 오류가 있거나 미완료인 대진은 후보에서 제외한다.
3. **별도 시드 51000~51029**: Search1500, 선택된 RoundSearch, 선택된 MacroMCTS의 3개 맞대결과 각 탐색기 대 PPO·TradeBuilding의 6개 대결을 한다. 9개 대진 × 30개 시드 × 2개 자리 = **540경기**다. 이 결과는 예산 선택에 다시 쓰지 않는다.

총 **660경기**로 오래 걸릴 수 있다. `--max-hours 12`가 지나면 현재 경기를 마친 뒤 멈춘다. **같은 명령을 다시 실행**하면 저장된 경기를 건너뛰고 이어서 진행한다. 노트북을 닫고 계속 돌리려면 전원 연결과 절전/덮개 닫기 동작 설정도 확인한다.

## 진행 상황 확인

```powershell
Get-Content results/teacher_stage3/budget/progress.json
Get-Content results/teacher_stage3/budget/summary.json
Get-Content results/teacher_stage3/selection.json
Get-Content results/teacher_stage3/final/progress.json
Get-Content results/teacher_stage3/final/summary.json
```

아직 만들어지지 않은 파일은 해당 단계에 도달하면 생긴다. `summary.json`의 `score_rate`는 앞에 적힌 탐색기의 승점률, `mean_margin`은 게임 점수 차, `paired_ci95`는 시드 쌍 단위 재표집 95% 구간이다. 시드가 한 쌍뿐이면 구간은 `null`이다. `valid=false`인 대진의 승점률은 실력 비교에 사용하지 않는다. 게임별 기록은 `games/game_00000.json` 형식으로 저장된다.

실험 설정은 출력 폴더의 `config.json`에 고정된다. 예산이나 시드 수를 바꿔 새 실험을 할 때는 **새 `--out-dir`**을 사용한다. 시간 상한 `--max-hours`만 바꿔 같은 실험을 재개할 수 있다.

## 장시간 실행을 별도 프로세스로 시작

터미널을 계속 붙잡아 두고 싶지 않을 때는 다음을 쓴다. `Start-Process`로 실행해도 Windows 절전 상태에서는 학습이 진행되지 않는다.

```powershell
Set-Location 'C:\5학년 2학기\강화학습\project\PuertoRico_AI_Competition'
$env:PYTHONPATH = 'C:\Users\user\AppData\Local\Programs\Python\Python311\Lib\site-packages'
$env:OMP_NUM_THREADS = '1'; $env:MKL_NUM_THREADS = '1'; $env:OPENBLAS_NUM_THREADS = '1'
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
$workdir = (Get-Location).Path
New-Item -ItemType Directory -Force results | Out-Null
$run = Start-Process -FilePath $python -ArgumentList @('-u','-m','tools.teacher_competition','--mode','all','--out-dir','results/teacher_stage3','--budgets','0.5,1,2.5','--pairs','5','--seed','41000','--final-pairs','30','--final-seed','51000','--max-hours','12') -WorkingDirectory $workdir -WindowStyle Hidden -RedirectStandardOutput 'results/teacher_stage3_run.log' -RedirectStandardError 'results/teacher_stage3_error.log' -PassThru
$run.Id | Set-Content results/teacher_stage3.pid
Get-Content results/teacher_stage3_run.log -Tail 10 -Wait
```

`-Wait` 화면은 Ctrl+C로 빠져나와도 별도 프로세스는 계속 실행된다. 확인: `Get-Process -Id (Get-Content results/teacher_stage3.pid) -ErrorAction SilentlyContinue`. 종료 후 다시 시작하려면 위의 `Start-Process` 부분을 재실행한다. 동일 출력 폴더에서 동시에 두 프로세스를 실행하면 안 된다.

## 빠른 점검

전체 실험 전에 작은 별도 폴더로 동작만 확인할 수 있다.

```powershell
& .\.venv\Scripts\python.exe -u -m tools.teacher_competition --mode all --out-dir results/teacher_stage3_smoke --budgets 0.03 --pairs 1 --seed 44001 --final-pairs 1 --final-seed 45001 --routine-s 0.03 --nodes 20 --mcts-simulations 20 --max-hours 1
```

이 값의 승률은 통계적 의미가 없다. 최종 비교는 위의 30개 별도 시드 결과로 판단한다.
