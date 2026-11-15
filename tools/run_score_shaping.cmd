@echo off
setlocal
pushd "%~dp0.."
if errorlevel 1 exit /b 1
set "PYTHONPATH=C:\Users\user\AppData\Local\Programs\Python\Python311\Lib\site-packages"
set "OMP_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"
if not exist "results\past_ppo_league_from_u20\update_028\student.pt" (
    echo Missing start checkpoint: results\past_ppo_league_from_u20\update_028\student.pt
    popd
    exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
    echo Missing Python environment: .venv\Scripts\python.exe
    popd
    exit /b 1
)
.venv\Scripts\python.exe -u -m tools.long_train_ppo --start-checkpoint results/past_ppo_league_from_u20/update_028/student.pt --out-dir results/score_shaping_from_past_u28 --train-pairs Search1500=12 SearchLite=8 PPO=6 MacroMCTS@0.5=6 --past-pairs 6 --past-checkpoints results/diverse_continuation_ppo_64_from_u2/update_005/student.pt results/diverse_continuation_ppo_64_from_u2/update_010/student.pt results/diverse_continuation_ppo_64_from_u2/update_015/student.pt results/past_ppo_league_from_u20/update_005/student.pt results/past_ppo_league_from_u20/update_010/student.pt results/past_ppo_league_from_u20/update_015/student.pt results/past_ppo_league_from_u20/update_020/student.pt results/past_ppo_league_from_u20/update_025/student.pt --score-shaping 0.25 --continue-on-reject --updates 20 --eval-every 5 --eval-pairs 12 --final-pairs 0 --learning-rate 1e-5 --epochs 2 --max-kl 0.03 --max-hours 168 --workers 4
set "run_status=%errorlevel%"
popd
exit /b %run_status%
