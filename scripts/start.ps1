# 一键启动（Windows）：启动平台，浏览器自动打开 http://localhost:8000 。Ctrl+C 停止。
#
#   .\start.bat                       只在本机访问
#   .\start.bat --no-open             不自动开浏览器
#   .\start.bat --host 100.x.y.z      让别的电脑（例如经 Tailscale）访问；能打开页面的人就能动机械臂，别用 0.0.0.0
#   .\start.bat --stop                上次没关干净、8000 端口被占时用
$ErrorActionPreference = "Continue"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONIOENCODING = "utf-8"

$RepoDir = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $RepoDir ".venv\Scripts\python.exe"
Set-Location $RepoDir
Remove-Item Env:CONDA_PREFIX, Env:VIRTUAL_ENV -ErrorAction SilentlyContinue

if (-not (Test-Path $Py)) {
    Write-Host "还没安装：先双击 install.bat（或运行 .\install.bat）" -ForegroundColor Red
    exit 1
}
& $Py -m lelab.scripts.lelab @args
exit $LASTEXITCODE
