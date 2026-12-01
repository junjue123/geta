<#
  SOW 侧：把仓库当前分支打成 git bundle，并起一个临时 HTTP 服务，供 JUNJUE 拉取。
  为什么这么绕：SOW 上没有任何 GitHub 凭据（GCM 会挂在 credential get），
  JUNJUE 上有凭据但没代码；用 bundle 当桥，一台出包、一台推送。

  用法（在 SOW 仓库根目录）：
    powershell -NoProfile -ExecutionPolicy Bypass -File tools\push\serve_bundle.ps1
    # 拿它打印的 URL 去 JUNJUE 上跑 recv_and_push.ps1
    powershell -NoProfile -ExecutionPolicy Bypass -File tools\push\serve_bundle.ps1 -Stop

  参数：
    -Repo        仓库根（默认本脚本往上两级）
    -Branch      要出包的分支（默认 feature/daco）
    -OutDir      中转目录（默认 D:\geta\logs\pushrelay）
    -BundleName  bundle 文件名（默认 geta_daco.bundle）
    -Port        HTTP 端口（默认 18080）
    -Stop        只停掉上一次起的服务
#>
param(
    [string]$Repo       = (Resolve-Path (Join-Path $PSScriptRoot "..\.." -ErrorAction Stop)).Path,
    [string]$Branch     = "feature/daco",
    [string]$OutDir     = "D:\geta\logs\pushrelay",
    [string]$BundleName = "geta_daco.bundle",
    [int]   $Port       = 18080,
    [switch]$Stop
)
$ErrorActionPreference = "Stop"

if (-not (Test-Path $OutDir)) { New-Item -ItemType Directory -Force -Path $OutDir | Out-Null }
$pidFile = Join-Path $OutDir "server.pid"

if ($Stop) {
    if (Test-Path $pidFile) {
        $oldPid = [int]((Get-Content -LiteralPath $pidFile -Raw).Trim())
        $proc = Get-Process -Id $oldPid -ErrorAction SilentlyContinue
        if ($proc) { $proc | Stop-Process -Force; "STOPPED pid=$oldPid" } else { "PID $oldPid 已不在" }
        Remove-Item -LiteralPath $pidFile -Force
    } else {
        "没有 server.pid，无需停止"
    }
    return
}

$cur = (& git -C $Repo rev-parse --abbrev-ref HEAD).Trim()
if ($cur -ne $Branch) { throw "当前分支是 $cur，不是 $Branch；先切分支再出包" }
$tip  = (& git -C $Repo rev-parse --short HEAD).Trim()
$dirty = (& git -C $Repo status --porcelain | Measure-Object).Count

$bundle = Join-Path $OutDir $BundleName
if (Test-Path $bundle) { Remove-Item -LiteralPath $bundle -Force }
& git -C $Repo bundle create $bundle $Branch | Out-Null
if ($LASTEXITCODE -ne 0) { throw "git bundle create 失败" }

$py = "F:\anaconda\envs\d2l\python.exe"
if (-not (Test-Path $py)) { $py = (Get-Command python -ErrorAction Stop).Source }
if (Test-Path $pidFile) {
    $oldPid = [int]((Get-Content -LiteralPath $pidFile -Raw).Trim())
    Get-Process -Id $oldPid -ErrorAction SilentlyContinue | Stop-Process -Force
    Remove-Item -LiteralPath $pidFile -Force
}
$logOut = Join-Path $OutDir "server.out"
$logErr = Join-Path $OutDir "server.err"
$bat = Join-Path $OutDir "serve.bat"
# 用 WMI 创建进程 + 批处理文件转义：进程完全脱离当前控制台（Start-Process 会让嵌套 powershell 一直等子进程），
# 批处理里再处理带空格的路径，避免 cmd /c 的多层引号问题。
$batLines = @(
    "@echo off",
    "`"$py`" -m http.server $Port --bind 0.0.0.0 --directory `"$OutDir`" > `"$logOut`" 2> `"$logErr`""
)
[System.IO.File]::WriteAllLines($bat, $batLines, (New-Object System.Text.ASCIIEncoding))
$res = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine      = "cmd.exe /c `"$bat`""
    CurrentDirectory = $OutDir
}
if ($res.ReturnValue -ne 0) { throw "创建 HTTP 服务进程失败，ReturnValue=$($res.ReturnValue)" }
Start-Sleep -Seconds 3
$conn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $conn) { throw "HTTP 服务没起来（端口 $Port 未监听），看 $logErr" }
$srvPid = $conn.OwningProcess
$srvPid | Set-Content -LiteralPath $pidFile -Encoding ascii
Start-Sleep -Seconds 1

$ip = (Get-NetIPAddress -AddressFamily IPv4 |
        Where-Object { $_.IPAddress -notlike '127.*' -and $_.IPAddress -notlike '169.254.*' } |
        Sort-Object -Property @{ Expression = { if ($_.IPAddress -like '10.*' -or $_.IPAddress -like '192.168.*') { 0 } else { 1 } } } |
        Select-Object -First 1).IPAddress
$probe = Test-NetConnection 127.0.0.1 -Port $Port -InformationLevel Quiet

$sizeMB = [math]::Round((Get-Item $bundle).Length / 1MB, 2)
"======== bundle ready ========"
"repo      : $Repo"
"branch    : $cur @ $tip"
"uncommitted files: $dirty（bundle 只含已提交内容）"
"bundle    : $bundle ($sizeMB MB)"
"server    : pid=$srvPid listening=$probe"
"URL       : http://${ip}:$Port/$BundleName"
"JUNJUE 上执行："
"  powershell -NoProfile -ExecutionPolicy Bypass -File C:\Users\junjueli\geta_push\recv_and_push.ps1 -SowUrl http://${ip}:$Port/$BundleName"
"用完记得回来跑：-Stop"
