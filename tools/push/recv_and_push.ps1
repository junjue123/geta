<#
  JUNJUE 侧：从 SOW 的临时 HTTP 服务下载 bundle，喂给本地镜像，再用本机 GCM 凭据快进 push。
  JUNJUE 上有 GitHub 凭据（cmdkey: git:https://github.com, user=junjue123），SOW 上没有，
  所以推送固定走这条链：SOW 出包 -> 本机拉包 -> 本机 push。

  用法：
    powershell -NoProfile -ExecutionPolicy Bypass -File C:\Users\junjueli\geta_push\recv_and_push.ps1 `
        -SowUrl http://10.242.0.100:18080/geta_daco.bundle

  参数：
    -SowUrl      SOW 上 serve_bundle.ps1 打印的 URL
    -WorkDir     本机工作目录（默认 C:\Users\junjueli\geta_push）
    -Branch      要推的分支（默认 feature/daco）
    -RemoteName  远端名（默认 origin）
    -RemoteUrl   远端地址（默认 https://github.com/junjue123/geta.git）
    -DryRun      只下载+对齐+比对，不推
#>
param(
    [Parameter(Mandatory = $true)][string]$SowUrl,
    [string]$WorkDir    = "C:\Users\junjueli\geta_push",
    [string]$Branch     = "feature/daco",
    [string]$RemoteName = "origin",
    [string]$RemoteUrl  = "https://github.com/junjue123/geta.git",
    [switch]$DryRun
)
$ErrorActionPreference = "Stop"
$env:GCM_INTERACTIVE = "never"       # 有凭据就能静默走，没凭据就快速失败，不挂 GUI

if (-not (Test-Path $WorkDir)) { New-Item -ItemType Directory -Force -Path $WorkDir | Out-Null }
$bundle = Join-Path $WorkDir "incoming.bundle"
$repo   = Join-Path $WorkDir "repo"

# 1) 下载 bundle
$sw = [System.Diagnostics.Stopwatch]::StartNew()
Invoke-WebRequest -Uri $SowUrl -OutFile $bundle -TimeoutSec 120 -UseBasicParsing
$sw.Stop()
"DOWNLOAD ok bytes=$((Get-Item $bundle).Length) sec=$([math]::Round($sw.Elapsed.TotalSeconds, 2))"

# 2) 本地镜像对齐（首次 clone，之后 fetch + 强制对齐到 bundle 的 tip）
if (Test-Path (Join-Path $repo ".git")) {
    & git -C $repo fetch $bundle "refs/heads/$Branch`:refs/pushrelay/$Branch" --force | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "fetch from bundle 失败" }
    & git -C $repo checkout -B $Branch "refs/pushrelay/$Branch" --quiet
    if ($LASTEXITCODE -ne 0) { throw "checkout $Branch 失败" }
} else {
    & git clone $bundle $repo -b $Branch --quiet
    if ($LASTEXITCODE -ne 0) { throw "clone from bundle 失败" }
}

$localTip = (& git -C $repo rev-parse HEAD).Trim()

# 3) 远端配置
$remotes = (& git -C $repo remote).Trim()
if ($remotes -match "(^|\s)$RemoteName(\s|$)") {
    & git -C $repo remote set-url $RemoteName $RemoteUrl
} else {
    & git -C $repo remote add $RemoteName $RemoteUrl
}

# 4) 比对远端 tip
$remoteLine = (& git -C $repo ls-remote $RemoteName "refs/heads/$Branch" 2>$null | Select-Object -First 1)
$remoteTip = if ($remoteLine) { ($remoteLine -split "`t")[0] } else { "" }
"LOCAL  $Branch = $($localTip.Substring(0,7))"
"REMOTE $Branch = $(if ($remoteTip) { $remoteTip.Substring(0,7) } else { '(分支不存在)' })"

if ($remoteTip -eq $localTip) {
    "ALREADY UP TO DATE，无需推送"
    return
}

# 快进校验：远端 tip 必须是本地 tip 的祖先，否则需要人工判断
if ($remoteTip) {
    & git -C $repo cat-file -e "$remoteTip^{commit}" 2>$null
    if ($LASTEXITCODE -ne 0) {
        & git -C $repo fetch $RemoteName $Branch --quiet
    }
    & git -C $repo merge-base --is-ancestor $remoteTip $localTip
    if ($LASTEXITCODE -ne 0) {
        throw "远端 $remoteTip 不是本地 $localTip 的祖先，不是快进推送；请人工确认（可能需要 rebase 或 force）"
    }
    "FASTFORWARD ok"
}

if ($DryRun) { "DRYRUN，未推送"; return }

# 5) 推送
# git 把进度信息写 stderr，$ErrorActionPreference=Stop 时会被当成异常把脚本中断（推送其实已经成功），
# 所以这里临时放宽成 Continue，再只看 exit code。
$oldEA = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$pushOut = (& git -C $repo push $RemoteName $Branch 2>&1 | Out-String)
$pushCode = $LASTEXITCODE
$ErrorActionPreference = $oldEA
$pushOut.Trim() -split "`r?`n" | ForEach-Object { $_ }
if ($pushCode -ne 0) { throw "git push 失败（凭据或网络问题），exit=$pushCode" }

# 6) 复核
$afterLine = (& git -C $repo ls-remote $RemoteName "refs/heads/$Branch" | Select-Object -First 1)
$afterTip = ($afterLine -split "`t")[0]
"VERIFY remote=$($afterTip.Substring(0,7)) local=$($localTip.Substring(0,7)) " + $(if ($afterTip -eq $localTip) { "PASS" } else { "FAIL" })
