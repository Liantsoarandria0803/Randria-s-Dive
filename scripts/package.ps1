# Build the single executable used by setup and the GitHub updater.
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
$previousTargetDir = $env:CARGO_TARGET_DIR
try {
    # Keep Cargo's writable build cache outside the synchronized target/ directory.
    $buildRoot = Join-Path $PWD 'build\cargo'
    $env:CARGO_TARGET_DIR = $buildRoot
    cargo rustc --locked --release -p buadive-app --bin buadive -j 2 -- -C target-feature=+crt-static
    if ($LASTEXITCODE -ne 0) { throw 'Release build failed' }
    $app = Join-Path $buildRoot 'release\buadive.exe'
    $setup = Join-Path $PWD 'target\release\Randrias-Dive-Setup.exe'
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $setup) | Out-Null
    Copy-Item -LiteralPath $app -Destination $setup -Force
    & $setup --version
    if ($LASTEXITCODE -ne 0) { throw 'Installer version check failed' }
    Get-FileHash -LiteralPath $setup -Algorithm SHA256
} finally {
    if ($null -eq $previousTargetDir) {
        Remove-Item Env:CARGO_TARGET_DIR -ErrorAction SilentlyContinue
    } else {
        $env:CARGO_TARGET_DIR = $previousTargetDir
    }
    Pop-Location
}
