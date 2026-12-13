#Requires -Version 7.0
<#
.SYNOPSIS
    构建 Unbound 3D Showcase Windows x64 便携包（.zip）与扁平增量根目录（delta_root）。
.DESCRIPTION
    严格仅打包 apps/sandbox 产物（unbound-3d-showcase.exe + unbound-3d-showcase-updater.exe）。
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$Version,

    [string]$TargetDir = "target/x86_64-pc-windows-msvc/release",

    [string]$OutDir = "dist",

    [string]$DeltaRoot = ""
)

$ErrorActionPreference = 'Stop'

$CleanVersion = ($Version -replace '^v', '').Trim()
if ([string]::IsNullOrWhiteSpace($CleanVersion)) {
    throw "Version must not be empty."
}

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ResolvedTarget = if ([System.IO.Path]::IsPathRooted($TargetDir)) {
    $TargetDir
} else {
    Join-Path $RepoRoot $TargetDir
}
$ResolvedOut = if ([System.IO.Path]::IsPathRooted($OutDir)) {
    $OutDir
} else {
    Join-Path $RepoRoot $OutDir
}

$ShowcaseExe = Join-Path $ResolvedTarget "unbound-3d-showcase.exe"
$UpdaterExe = Join-Path $ResolvedTarget "unbound-3d-showcase-updater.exe"
$IconIco = Join-Path $RepoRoot "assets\icons\unbound-3d-showcase.ico"
$NoticesFile = Join-Path $RepoRoot "THIRD_PARTY_NOTICES.md"

foreach ($required in @($ShowcaseExe, $UpdaterExe, $IconIco)) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Required build artifact not found: $required"
    }
}

New-Item -ItemType Directory -Force -Path $ResolvedOut | Out-Null

# 1. 准备带 .portable 标记的便携包暂存目录
$StageParent = Join-Path ([System.IO.Path]::GetTempPath()) ("unbound-3d-showcase-win-portable-" + [System.Guid]::NewGuid().ToString("N"))
$StageRoot = Join-Path $StageParent "unbound-3d-showcase"
New-Item -ItemType Directory -Force -Path (Join-Path $StageRoot "assets\icons") | Out-Null

try {
    Copy-Item -LiteralPath $ShowcaseExe -Destination (Join-Path $StageRoot "unbound-3d-showcase.exe")
    Copy-Item -LiteralPath $UpdaterExe -Destination (Join-Path $StageRoot "unbound-3d-showcase-updater.exe")
    Copy-Item -LiteralPath $IconIco -Destination (Join-Path $StageRoot "assets\icons\unbound-3d-showcase.ico")
    if (Test-Path -LiteralPath $NoticesFile -PathType Leaf) {
        Copy-Item -LiteralPath $NoticesFile -Destination (Join-Path $StageRoot "THIRD_PARTY_NOTICES.md")
    }

    # 写入便携模式标记文件，供运行时识别 Portable 布局
    Set-Content -LiteralPath (Join-Path $StageRoot ".portable") -Value "portable" -NoNewline -Encoding UTF8

    $StableZip = Join-Path $ResolvedOut "unbound-3d-showcase-windows-x64.zip"
    $VersionedZip = Join-Path $ResolvedOut "unbound-3d-showcase_${CleanVersion}_windows-x64_portable.zip"

    Compress-Archive -Path $StageRoot -DestinationPath $StableZip -Force
    Copy-Item -LiteralPath $StableZip -Destination $VersionedZip -Force

    Write-Host "Built Windows portable archives:"
    Write-Host "  - $StableZip"
    Write-Host "  - $VersionedZip"
}
finally {
    if (Test-Path -LiteralPath $StageParent) {
        Remove-Item -LiteralPath $StageParent -Recurse -Force
    }
}

# 2. 准备扁平 delta_root（不含 .portable 标记，供 pengj-updater pack-manifest 扫描）
if (-not [string]::IsNullOrWhiteSpace($DeltaRoot)) {
    $ResolvedDelta = if ([System.IO.Path]::IsPathRooted($DeltaRoot)) {
        $DeltaRoot
    } else {
        Join-Path $RepoRoot $DeltaRoot
    }
    if (Test-Path -LiteralPath $ResolvedDelta) {
        Remove-Item -LiteralPath $ResolvedDelta -Recurse -Force
    }
    New-Item -ItemType Directory -Force -Path (Join-Path $ResolvedDelta "assets\icons") | Out-Null

    Copy-Item -LiteralPath $ShowcaseExe -Destination (Join-Path $ResolvedDelta "unbound-3d-showcase.exe")
    Copy-Item -LiteralPath $UpdaterExe -Destination (Join-Path $ResolvedDelta "unbound-3d-showcase-updater.exe")
    Copy-Item -LiteralPath $IconIco -Destination (Join-Path $ResolvedDelta "assets\icons\unbound-3d-showcase.ico")
    if (Test-Path -LiteralPath $NoticesFile -PathType Leaf) {
        Copy-Item -LiteralPath $NoticesFile -Destination (Join-Path $ResolvedDelta "THIRD_PARTY_NOTICES.md")
    }

    Write-Host "Prepared flat Windows delta root: $ResolvedDelta"
}
