# Build all four moe_pong firmwares with the Pico VS Code extension's toolchain.
#   powershell -File tools\build.ps1
. "$PSScriptRoot\common.ps1"

$env:PICO_SDK_PATH = Join-Path $Sdk 'sdk\2.3.1'
$env:Path = @(
    (Join-Path $Sdk 'cmake\v4.3.4\bin'),
    (Join-Path $Sdk 'ninja\v1.13.2'),
    (Join-Path $Sdk 'toolchain\15_2_Rel1\bin'),
    $env:Path
) -join ';'

if (-not (Test-Path (Join-Path $BuildDir 'build.ninja'))) {
    cmake -S (Join-Path $Root 'moe_pong') -B $BuildDir -G Ninja -DPICO_BOARD=pico2 `
          "-Dpicotool_DIR=$(Join-Path $Sdk 'picotool\2.3.1\picotool')"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
ninja -C $BuildDir
exit $LASTEXITCODE
