<#
.SYNOPSIS
    构建并发布 Ballast 原生 Windows WebView2 桌面端（Ballast.exe）。
.DESCRIPTION
    1. 检查/生成多分辨率 Ballast 品牌图标（assets\ballast.ico）
    2. 调用 dotnet publish -c Release -r win-x64 发布到 N:\投资系统\发布\Ballast桌面版\
    3. 输出发布目录文件清单与体积
#>
[CmdletBinding()]
param(
    [string]$OutputDir = "N:\投资系统\发布\Ballast桌面版",
    [switch]$FrameworkDependent,
    [switch]$RegenerateIcon
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$DesktopDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$SystemRoot = Split-Path -Parent $DesktopDir
$Csproj = Join-Path $DesktopDir "Ballast.Desktop.csproj"
$IconScript = Join-Path $DesktopDir "assets\generate_icon.py"
$IconFile = Join-Path $DesktopDir "assets\ballast.ico"
$VenvPython = Join-Path $SystemRoot ".venv\Scripts\python.exe"

Write-Host "=== Ballast 桌面端构建 ===" -ForegroundColor Cyan
Write-Host "源码目录: $DesktopDir"
Write-Host "发布目录: $OutputDir"

# 1. 确保图标存在
if ($RegenerateIcon -or -not (Test-Path $IconFile)) {
    if (-not (Test-Path $VenvPython)) {
        throw "未找到项目 Python 环境: $VenvPython"
    }
    Write-Host "[1/4] 生成 Ballast 品牌图标..." -ForegroundColor Yellow
    & $VenvPython -X utf8 -B $IconScript
    if ($LASTEXITCODE -ne 0) {
        throw "图标生成失败，退出码 $LASTEXITCODE"
    }
} else {
    Write-Host "[1/4] 复用已有品牌图标: $IconFile" -ForegroundColor DarkGray
}

# 2. 若已有 Ballast.exe 在运行，先优雅关闭，避免覆盖锁文件
$existingExe = Join-Path $OutputDir "Ballast.exe"
$running = Get-Process -Name "Ballast" -ErrorAction SilentlyContinue
if ($running) {
    Write-Host "[2/4] 检测到正在运行的 Ballast.exe，正在优雅关闭..." -ForegroundColor Yellow
    Start-Process -FilePath $existingExe -ArgumentList "--exit" -Wait
    $running | Wait-Process -Timeout 10
} else {
    Write-Host "[2/4] 无正在运行的 Ballast.exe 实例" -ForegroundColor DarkGray
}

# 3. 外网入口默认地址：从本机 remote_url.local.txt 生成 RemoteDefaults.g.cs（两者都不进公开仓库）
$remoteUrl = (Get-Content -LiteralPath (Join-Path $PSScriptRoot "remote_url.local.txt") -Raw -Encoding utf8).Trim()
Set-Content -LiteralPath (Join-Path $PSScriptRoot "RemoteDefaults.g.cs") -Encoding utf8 -Value @"
namespace Ballast.Desktop;

internal static class RemoteDefaults
{
    public const string Url = "$remoteUrl";
}
"@

# 4. 就地发布，保留用户的 Ballast.json
New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null

$selfContained = if ($FrameworkDependent) { "false" } else { "true" }
Write-Host "[3/4] 执行 dotnet publish (Release, win-x64, SelfContained=$selfContained)..." -ForegroundColor Yellow

$publishArgs = @(
    "publish", $Csproj,
    "-c", "Release",
    "-r", "win-x64",
    "--self-contained", $selfContained,
    "-p:PublishSingleFile=true",
    "-p:IncludeNativeLibrariesForSelfExtract=true",
    "-p:EnableCompressionInSingleFile=true",
    "-p:DebugType=none",
    "-p:DebugSymbols=false",
    "-clp:Summary",
    "-o", $OutputDir
)

& dotnet @publishArgs
if ($LASTEXITCODE -ne 0) {
    throw "dotnet publish 失败，退出码 $LASTEXITCODE"
}

# 4. 输出产物清单

Write-Host "[4/4] 发布完成，产物清单：" -ForegroundColor Green
$files = @(Get-ChildItem -LiteralPath $OutputDir -File | Sort-Object Name)
$files | Format-Table Name, @{Label="SizeMB"; Expression={[Math]::Round($_.Length / 1MB, 2)}}, @{Label="Bytes"; Expression={$_.Length}}, LastWriteTime -AutoSize

$totalBytes = 0L
foreach ($f in $files) { $totalBytes += $f.Length }
Write-Host ("总计 {0} 个文件，{1:N2} MB" -f $files.Count, ($totalBytes / 1MB)) -ForegroundColor Cyan
