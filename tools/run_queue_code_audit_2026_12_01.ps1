# 2026-12-01 audit queue: serial only; never overwrite existing outputs.
$ErrorActionPreference = "Continue"
$repo = "D:\geta\geta-main\geta-main_origin"
$py = "F:\anaconda\envs\d2l\python.exe"
Set-Location -LiteralPath $repo

$running = Get-CimInstance Win32_Process | Where-Object {
  $_.Name -match "python" -and $_.CommandLine -match "train.py" -and
  $_.CommandLine -match "geta-main_origin"
}
if ($running) {
  throw "Another Geta training process is running; keep this batch queued."
}

$queue = @(
  "configs\audit_decision_fixed_nstd_3ep.yaml",
  "configs\audit_decision_hybrid_nstd_3ep.yaml",
  "configs\audit_chankl_target_3ep.yaml",
  "configs\audit_chankl_schedule_3ep.yaml"
)

foreach ($cfg in $queue) {
  $name = [IO.Path]::GetFileNameWithoutExtension($cfg)
  $log = "outputs\$name.log"
  $t0 = Get-Date
  Write-Output ("[" + $t0.ToString("HH:mm:ss") + "] START " + $name)
  & $py -u train.py $cfg *> $log
  $code = $LASTEXITCODE
  $dt = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
  Write-Output ("[" + (Get-Date).ToString("HH:mm:ss") + "] END " + $name + " exit=" + $code + " " + $dt + "min")
}
Write-Output ("[" + (Get-Date).ToString("HH:mm:ss") + "] QUEUE DONE")
