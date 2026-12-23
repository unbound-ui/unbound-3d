#Requires -Version 7.0
<#
.SYNOPSIS
    使用预编译 unbound-installer（锁定 v0.6.0 + SHA-256 强校验，保留源码构建回退）
    构建 Unbound 3D Showcase Windows x64 Fluent Setup 安装程序（.exe）。
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$Version,

    [string]$TargetDir = "target/x86_64-pc-windows-msvc/release",

    [string]$OutDir = "dist",

    [string]$InstallerVersion = "v0.6.0",

    [string]$InstallerRepo = "unbound-ui/unbound-installer",

    [string]$CacheDir = ".cache/unbound-installer",

    [switch]$ForceSourceBuild
)

$ErrorActionPreference = 'Stop'

# 锁定版本的内置 SHA-256 锚点（与上游 SHA256SUMS.txt 双重校验）
$PinnedChecksums = @{
    "v0.6.0" = @{
        "unbound-installer-cli.exe"         = "4935599ee3647c139e97295ff3c044bbbbae70dd70d0d9ee2dc583d3ebb8dd78"
        "unbound-installer.exe"             = "af66d10a81c955559567e8904906dccb8b6ba4093d1dd9f77b5c3a2946e83e80"
        "unbound-installer-windows-x64.zip" = "b4d0c4dc5767f4ff226b4b8e888056073ff97a6024344e61c7804979811dfdc9"
    }
    "v0.5.2" = @{
        "unbound-installer-cli.exe"         = "eeb1e5f9d3eef5f3e3c2b94614fe5aaddccd06f76099972c39bf34f8fe73e2e8"
        "unbound-installer.exe"             = "5b421332f7adfabb47eddecf16e4d7d340a413a998c8f604155ee0b96f324a23"
        "unbound-installer-windows-x64.zip" = "9a612db9c23ae2f5b4611fa298d93f15e3b626f112a4007d186a76104aba3cba"
    }
    "v0.4.0" = @{
        "unbound-installer-cli.exe"         = "442bcbec1f42b6f2fc025624b39f2fc8c09f5edc1282270bf6673c6e00ee698f"
        "unbound-installer.exe"             = "8b37821ec1890b2c550616115dc859e881bab4dd2f5db8daf169695e042dee2a"
        "unbound-installer-windows-x64.zip" = "0c7d2f5915668b375cbb89c0b45cc67047cbff08612aebd755ef2d98aa975235"
    }
    "v0.3.0" = @{
        "unbound-installer-cli.exe"         = "401c54d0de49dc1292c031416e797dfda1424cf916716b89589bb9fdd8732b15"
        "unbound-installer.exe"             = "7974a3ca057b14b87b62edeff6b485c00187557778a0611e217435fd4f6bf23a"
        "unbound-installer-windows-x64.zip" = "9fa2dddac256da8eca7d0151d3ad7364322fa052578764d7a9a580aed01c0c95"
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
