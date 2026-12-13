# Qwen2.5-0.5B P5 C9 K2x5 (24% fewer params), 1500 steps, v2 recipe + evaluation. Resumable; keeps the PC awake while it runs.
$ErrorActionPreference = 'Continue'
Set-Location (Join-Path $PSScriptRoot '..\..')   # repo root
$env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONUTF8 = '1'; $env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'
Add-Type -Namespace W -Name P -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[W.P]::SetThreadExecutionState([uint32]'0x80000001') | Out-Null   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
$out = 'runs/qwen-loop-p5c9'
"train start $(Get-Date -Format s)" | Add-Content "$out/status.log"
& .\.venv\Scripts\python.exe scripts/uptrain.py --model Qwen/Qwen2.5-0.5B --prelude 5 --coda 9 --core-layers 2 --core-init average --max-iters 5 --lora-r 64 --lora-init svd --seq-len 512 --batch-size 2 --grad-accum 16 --steps 1500 --lr 2e-4 --warmup 100 --kd-weight 1 --lm-weight 0.1 --hidden-kd trajectory --hidden-weight 1.0 --log-every 10 --bptt-k 2 --fp16 --grad-ckpt --save-every 200 --resume --output $out >> "$out/stdout.log" 2>> "$out/stderr.log"
"train exit $LASTEXITCODE $(Get-Date -Format s)" | Add-Content "$out/status.log"
if ($LASTEXITCODE -eq 0) {
  $e = @('scripts/evaluate.py','--model','Qwen/Qwen2.5-0.5B','--checkpoint',$out,'--prelude','5','--coda','9','--core-layers','2','--core-init','average','--iters','1,2,3,4,5,6,7','--seq-len','512','--max-eval-tokens','100000','--gen-tokens','64','--variants','looped')
  & .\.venv\Scripts\python.exe @e --out results/qwen_p5c9 >> "$out/eval_stdout.log" 2>> "$out/eval_stderr.log"
  & .\.venv\Scripts\python.exe @e --halting kl --halting-threshold 5e-2 --out results/qwen_p5c9_kl5e-2 >> "$out/eval_stdout.log" 2>> "$out/eval_stderr.log"
  "eval exit $LASTEXITCODE $(Get-Date -Format s)" | Add-Content "$out/status.log"
}
[W.P]::SetThreadExecutionState([uint32]'0x80000000') | Out-Null   # release keep-awake
