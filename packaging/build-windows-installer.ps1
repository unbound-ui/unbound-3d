#Requires -Version 7.0
<#
.SYNOPSIS
    使用预编译 unbound-installer（锁定 v0.2.0 + SHA-256 强校验，保留源码构建回退）
    构建 Unbound 3D Showcase Windows x64 Fluent Setup 安装程序（.exe）。
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$Version,

    [string]$TargetDir = "target/x86_64-pc-windows-msvc/release",

    [string]$OutDir = "dist",

    [string]$InstallerVersion = "v0.2.0",

    [string]$InstallerRepo = "unbound-ui/unbound-installer",

    [string]$CacheDir = ".cache/unbound-installer",

    [switch]$ForceSourceBuild
)

$ErrorActionPreference = 'Stop'

# 锁定版本的内置 SHA-256 锚点（与上游 SHA256SUMS.txt 双重校验）
$PinnedChecksums = @{
    "v0.2.0" = @{
        "unbound-installer-cli.exe"         = "b7a55dd11066c541683bfce0b546c0922085b704bdfb9e9057b0efe5ea0ba089"
        "unbound-installer.exe"             = "eead1c5129a450936ba1bc2016fe6189318b22b18c552e8a86fa78ec748a5862"
        "unbound-installer-windows-x64.zip" = "35a9a72aab5d899378378d2854dba137cbac2f338d50f455ee7a4d5137f27780"
    }
}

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
$ResolvedCache = if ([System.IO.Path]::IsPathRooted($CacheDir)) {
    $CacheDir
} else {
    Join-Path $RepoRoot $CacheDir
}

$ShowcaseExe = Join-Path $ResolvedTarget "unbound-3d-showcase.exe"
$UpdaterExe = Join-Path $ResolvedTarget "unbound-3d-showcase-updater.exe"
$IconIco = Join-Path $RepoRoot "assets\icons\unbound-3d-showcase.ico"
$IconPng = Join-Path $RepoRoot "assets\icons\unbound-3d-showcase-256.png"
$ManifestTemplate = Join-Path $RepoRoot "packaging\installer.toml"
$NoticesFile = Join-Path $RepoRoot "THIRD_PARTY_NOTICES.md"

foreach ($required in @($ShowcaseExe, $UpdaterExe, $IconIco, $ManifestTemplate)) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Required input file not found: $required"
    }
}

function Parse-Sha256Sums {
    param([string]$Path)
    $map = @{}
    foreach ($line in Get-Content -LiteralPath $Path) {
        if ($line -match '^([0-9a-fA-F]{64})\s+\*?(.+)$') {
            $map[$Matches[2].Trim()] = $Matches[1].ToLowerInvariant()
        }
    }
    return $map
}

function Assert-FileSha256 {
    param(
        [string]$Path,
        [string]$ExpectedHash,
        [string]$Label
    )
    $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash.ToLowerInvariant()
    if ($actual -ne $ExpectedHash.ToLowerInvariant()) {
        throw "SHA-256 verification failed for ${Label}: expected=$ExpectedHash, actual=$actual"
    }
}

function Build-InstallerFromSource {
    param(
        [string]$RepoSlug,
        [string]$Tag,
        [string]$DestDir
    )
    Write-Warning "Falling back to building unbound-installer ($Tag) from source..."
    $SrcDir = Join-Path ([System.IO.Path]::GetTempPath()) ("unbound-installer-src-" + [System.Guid]::NewGuid().ToString("N"))
    try {
        & git clone --depth 1 --branch $Tag "https://github.com/$RepoSlug.git" $SrcDir
        if ($LASTEXITCODE -ne 0) {
            throw "git clone failed for $RepoSlug@$Tag"
        }
        Push-Location $SrcDir
        try {
            & cargo build --release -p unbound-installer-cli -p unbound-installer
            if ($LASTEXITCODE -ne 0) {
                throw "cargo build failed for unbound-installer@$Tag"
            }
        }
        finally {
            Pop-Location
        }
        New-Item -ItemType Directory -Force -Path $DestDir | Out-Null
        Copy-Item -LiteralPath (Join-Path $SrcDir "target\release\unbound-installer-cli.exe") -Destination (Join-Path $DestDir "unbound-installer-cli.exe") -Force
        Copy-Item -LiteralPath (Join-Path $SrcDir "target\release\unbound-installer.exe") -Destination (Join-Path $DestDir "unbound-installer.exe") -Force
    }
    finally {
        if (Test-Path -LiteralPath $SrcDir) {
            Remove-Item -LiteralPath $SrcDir -Recurse -Force
        }
    }
}

function Resolve-InstallerBinaries {
    param(
        [string]$RepoSlug,
        [string]$Tag,
        [string]$CacheRoot,
        [bool]$SourceOnly
    )
    $VersionDir = Join-Path $CacheRoot $Tag
    New-Item -ItemType Directory -Force -Path $VersionDir | Out-Null

    $CliBin = Join-Path $VersionDir "unbound-installer-cli.exe"
    $StubBin = Join-Path $VersionDir "unbound-installer.exe"
    $SumsPath = Join-Path $VersionDir "SHA256SUMS.txt"

    if ($SourceOnly) {
        Build-InstallerFromSource -RepoSlug $RepoSlug -Tag $Tag -DestDir $VersionDir
        return @{ Cli = $CliBin; Stub = $StubBin }
    }

    $BaseUrl = "https://github.com/$RepoSlug/releases/download/$Tag"
    $Headers = @{}
    if (-not [string]::IsNullOrWhiteSpace($env:GITHUB_TOKEN)) {
        $Headers["Authorization"] = "Bearer $env:GITHUB_TOKEN"
    } elseif (-not [string]::IsNullOrWhiteSpace($env:GH_TOKEN)) {
        $Headers["Authorization"] = "Bearer $env:GH_TOKEN"
    }

    try {
        Write-Host "Fetching SHA256SUMS.txt for $RepoSlug@$Tag..."
        Invoke-WebRequest -Uri "$BaseUrl/SHA256SUMS.txt" -OutFile $SumsPath -Headers $Headers -UseBasicParsing
        $ExpectedMap = Parse-Sha256Sums -Path $SumsPath

        foreach ($name in @("unbound-installer-cli.exe", "unbound-installer.exe")) {
            if (-not $ExpectedMap.ContainsKey($name)) {
                throw "SHA256SUMS.txt is missing entry for $name"
            }
            if ($PinnedChecksums.ContainsKey($Tag) -and $PinnedChecksums[$Tag].ContainsKey($name)) {
                $pinned = $PinnedChecksums[$Tag][$name]
                if ($ExpectedMap[$name] -ne $pinned) {
                    throw "Upstream SHA256SUMS.txt mismatch against pinned hash for ${name}@${Tag}: upstream=$($ExpectedMap[$name]), pinned=$pinned"
                }
            }
        }

        foreach ($name in @("unbound-installer-cli.exe", "unbound-installer.exe")) {
            $dst = Join-Path $VersionDir $name
            $needDownload = $true
            if (Test-Path -LiteralPath $dst -PathType Leaf) {
                $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $dst).Hash.ToLowerInvariant()
                if ($actual -eq $ExpectedMap[$name]) {
                    Write-Host "Reusing verified cached $name ($Tag)"
                    $needDownload = $false
                }
            }
            if ($needDownload) {
                Write-Host "Downloading $name ($Tag)..."
                Invoke-WebRequest -Uri "$BaseUrl/$name" -OutFile $dst -Headers $Headers -UseBasicParsing
                Assert-FileSha256 -Path $dst -ExpectedHash $ExpectedMap[$name] -Label $name
                Write-Host "Verified SHA-256 for $name"
            }
        }
    }
    catch {
        # 哈希校验不匹配必须硬失败，防止被篡改的产物静默回退
        if ($_.Exception.Message -match "SHA-256|mismatch") {
            throw
        }
        Write-Warning "Failed to download prebuilt unbound-installer ($Tag): $($_.Exception.Message)"
        Build-InstallerFromSource -RepoSlug $RepoSlug -Tag $Tag -DestDir $VersionDir
    }

    return @{ Cli = $CliBin; Stub = $StubBin }
}

$InstallerBins = Resolve-InstallerBinaries `
    -RepoSlug $InstallerRepo `
    -Tag $InstallerVersion `
    -CacheRoot $ResolvedCache `
    -SourceOnly ([bool]$ForceSourceBuild)

New-Item -ItemType Directory -Force -Path $ResolvedOut | Out-Null

$WorkDir = Join-Path ([System.IO.Path]::GetTempPath()) ("unbound-3d-showcase-win-setup-" + [System.Guid]::NewGuid().ToString("N"))
$PayloadRoot = Join-Path $WorkDir "payload"
$CoreDir = Join-Path $PayloadRoot "core"
$RenderedManifest = Join-Path $WorkDir "installer.toml"

try {
    New-Item -ItemType Directory -Force -Path (Join-Path $CoreDir "assets\icons") | Out-Null
    Copy-Item -LiteralPath $ShowcaseExe -Destination (Join-Path $CoreDir "unbound-3d-showcase.exe")
    Copy-Item -LiteralPath $UpdaterExe -Destination (Join-Path $CoreDir "unbound-3d-showcase-updater.exe")
    Copy-Item -LiteralPath $IconIco -Destination (Join-Path $CoreDir "assets\icons\unbound-3d-showcase.ico")
    if (Test-Path -LiteralPath $NoticesFile -PathType Leaf) {
        Copy-Item -LiteralPath $NoticesFile -Destination (Join-Path $CoreDir "THIRD_PARTY_NOTICES.md")
    }

    # 渲染临时清单：注入本次发版版本号与可选 256px 品牌图标 Base64
    $ManifestText = Get-Content -LiteralPath $ManifestTemplate -Raw -Encoding UTF8
    $ManifestText = [regex]::Replace($ManifestText, '(?m)^version\s*=\s*"[^"]+"', "version = `"$CleanVersion`"", 1)
    if (Test-Path -LiteralPath $IconPng -PathType Leaf) {
        $IconBase64 = [Convert]::ToBase64String([System.IO.File]::ReadAllBytes($IconPng))
        $ManifestText = $ManifestText.TrimEnd() + "`nicon_png_base64 = `"$IconBase64`"`n"
    }
    Set-Content -LiteralPath $RenderedManifest -Value $ManifestText -Encoding UTF8

    & $InstallerBins.Cli validate $RenderedManifest
    if ($LASTEXITCODE -ne 0) {
        throw "unbound-installer-cli validate failed (exit=$LASTEXITCODE)"
    }

    $SetupExe = Join-Path $ResolvedOut "unbound-3d-showcase_${CleanVersion}_windows-x64_setup.exe"
    & $InstallerBins.Cli pack `
        --manifest $RenderedManifest `
        --source $PayloadRoot `
        --stub $InstallerBins.Stub `
        --output $SetupExe `
        --level 9
    if ($LASTEXITCODE -ne 0) {
        throw "unbound-installer-cli pack failed (exit=$LASTEXITCODE)"
    }

    & $InstallerBins.Cli verify $SetupExe
    if ($LASTEXITCODE -ne 0) {
        throw "unbound-installer-cli verify failed (exit=$LASTEXITCODE)"
    }

    Write-Host "Built and verified Windows Fluent Setup installer: $SetupExe"
}
finally {
    if (Test-Path -LiteralPath $WorkDir) {
        Remove-Item -LiteralPath $WorkDir -Recurse -Force
    }
}
