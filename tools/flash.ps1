# Flash one board or all four, picked by role from boards.json.
#   powershell -File tools\flash.ps1 -Role ai
#   powershell -File tools\flash.ps1 -Role all
# -f asks picotool to reboot a running board into BOOTSEL over USB (works when
# its current firmware has USB stdio). Otherwise hold BOOTSEL while plugging in.
param([ValidateSet('human', 'ai', 'e1', 'e2', 'all')][string]$Role = 'all')
. "$PSScriptRoot\common.ps1"

$map = Get-BoardMap
$todo = if ($Role -eq 'all') { $Roles.Keys } else { @($Role) }
$failed = 0

foreach ($r in $todo) {
    $serial = $map.$r
    $uf2 = Join-Path $BuildDir ($Roles[$r] + '.uf2')
    if (-not $serial) { Write-Warning "$r has no serial in tools\boards.json"; $failed++; continue }
    if (-not (Test-Path $uf2)) { Write-Warning "$uf2 not built (run tools\build.ps1)"; $failed++; continue }
    Write-Output "== $r ($serial) <- $($Roles[$r]).uf2"
    & $Picotool load -x $uf2 --ser $serial -f
    if ($LASTEXITCODE -ne 0) { Write-Warning "${r}: picotool failed ($LASTEXITCODE)"; $failed++ }
}
exit $failed
