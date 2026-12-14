# List the Picos connected over USB: COM port, USB serial number, and the
# role boards.json gives that serial (if any).
#   powershell -File tools\boards.ps1
. "$PSScriptRoot\common.ps1"

$map = Get-BoardMap
$bySerial = @{}
foreach ($p in $map.PSObject.Properties) { if ($p.Value) { $bySerial[$p.Value] = $p.Name } }

$ports = @(Get-PicoPorts)
if ($ports.Count -eq 0) {
    Write-Output 'No Pico USB serial ports found. Is each board plugged in with a data cable, running firmware with USB stdio?'
    exit 1
}
$ports | ForEach-Object {
    [pscustomobject]@{
        Port   = $_.Port
        Serial = $_.Serial
        Role   = if ($bySerial.ContainsKey($_.Serial)) { $bySerial[$_.Serial] } else { '(unmapped)' }
    }
} | Format-Table -AutoSize
