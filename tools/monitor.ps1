# Read the USB serial output of the mapped boards, one log for all of them.
#   powershell -File tools\monitor.ps1               (until Ctrl+C)
#   powershell -File tools\monitor.ps1 -Seconds 120
# Lines look like:  15:04:05.123 ai    STAT role=AI t=12 ...
# Logs go to logs\session-<date>-<time>.log (not committed).
param(
    [int]$Seconds = 0,
    [string[]]$Role = @('human', 'ai', 'e1', 'e2')
)
. "$PSScriptRoot\common.ps1"

$Role  = @($Role | ForEach-Object { $_ -split ',' } | Where-Object { $_ })   # -Role e1,e2 via -File
$map   = Get-BoardMap
$ports = @(Get-PicoPorts)
$logDir = Join-Path $Root 'logs'
New-Item -ItemType Directory -Force $logDir | Out-Null
$log = Join-Path $logDir ('session-{0:yyyyMMdd-HHmmss}.log' -f (Get-Date))

$open = @()
foreach ($r in $Role) {
    $serial = $map.$r
    $p = $ports | Where-Object { $_.Serial -eq $serial } | Select-Object -First 1
    if (-not $serial -or -not $p) { Write-Warning "$r not connected (serial '$serial')"; continue }
    $sp = New-Object System.IO.Ports.SerialPort $p.Port, 115200
    $sp.DtrEnable = $true      # the Pico only sends stdio when DTR is set
    $sp.RtsEnable = $true
    $sp.Open()
    $open += [pscustomobject]@{ Role = $r; Port = $sp; Buf = '' }
    Write-Output "$r on $($p.Port)"
}
if ($open.Count -eq 0) { Write-Output 'No boards to monitor.'; exit 1 }

$end = if ($Seconds -gt 0) { (Get-Date).AddSeconds($Seconds) } else { [datetime]::MaxValue }
try {
    while ((Get-Date) -lt $end) {
        foreach ($o in $open) {
            $t = $o.Port.ReadExisting()
            if (-not $t) { continue }
            $o.Buf += $t
            while (($i = $o.Buf.IndexOf("`n")) -ge 0) {
                $line = $o.Buf.Substring(0, $i).TrimEnd("`r")
                $o.Buf = $o.Buf.Substring($i + 1)
                $s = '{0:HH:mm:ss.fff} {1,-5} {2}' -f (Get-Date), $o.Role, $line
                Add-Content -Path $log -Value $s
                Write-Output $s
            }
        }
        Start-Sleep -Milliseconds 50
    }
}
finally {
    $open | ForEach-Object { $_.Port.Close() }
    Write-Output "log: $log"
}
