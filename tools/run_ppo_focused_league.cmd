@echo off
setlocal
pushd "%~dp0.."
if errorlevel 1 exit /b 1
set "PYTHONPATH=C:\Users\user\AppData\Local\Programs\Python\Python311\Lib\site-packages"
set "OMP_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"
if not exist "results\score_shaping_from_past_u28\update_010\student.pt" (
    echo Missing starting champion checkpoint.
    popd
    exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
    echo Missing Python environment.
    popd
    exit /b 1
)
.venv\Scripts\python.exe -u -m tools.long_train_ppo --start-checkpoint results/score_shaping_from_past_u28/update_010/student.pt --out-dir results/ppo_focused_from_champion_u10 --train-pairs PPO=3 Search1500=5 MacroMCTS@0.5=4 Round@0.5=2 SearchLite=2 --recent-pairs 6 --past-pairs 16 --past-checkpoints results/diverse_continuation_ppo_64_from_u2/update_020/student.pt results/past_ppo_league_from_u20/update_010/student.pt results/past_ppo_league_from_u20/update_020/student.pt results/past_ppo_league_from_u20/update_028/student.pt results/score_shaping_from_past_u28/update_005/student.pt results/score_shaping_from_past_u28/update_010/student.pt results/score_shaping_from_past_u28/update_020/student.pt results/score_shaping_league_from_u10/update_010/student.pt results/score_shaping_league_from_u10/update_020/student.pt --eval-past-checkpoints results/past_ppo_league_from_u20/update_028/student.pt results/score_shaping_from_past_u28/update_020/student.pt results/score_shaping_league_from_u10/update_020/student.pt --score-shaping 0.25 --ppo-league-acceptance --continue-on-reject --updates 20 --eval-every 10 --eval-pairs 12 --final-pairs 0 --learning-rate 1e-5 --epochs 2 --max-kl 0.03 --max-hours 168 --workers 4
set "run_status=%errorlevel%"
popd
exit /b %run_status%
