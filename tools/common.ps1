# Shared paths and helpers for the moe_pong tools (dot-source this file).

$Root     = Split-Path $PSScriptRoot -Parent
$Sdk      = Join-Path $env:USERPROFILE '.pico-sdk'
$Picotool = Join-Path $Sdk 'picotool\2.3.1\picotool\picotool.exe'
$BuildDir = Join-Path $Root 'moe_pong\build'

# role -> firmware target
$Roles = [ordered]@{
    human = 'pong_human'
    ai    = 'pong_ai'
    e1    = 'expert_e1'
    e2    = 'expert_e2'
}

# Every Raspberry Pi USB serial port on this PC, with the board's USB serial number.
function Get-PicoPorts {
    Get-CimInstance Win32_PnPEntity |
        Where-Object { $_.PNPDeviceID -match 'VID_2E8A' -and $_.Name -match '\(COM\d+\)' } |
        ForEach-Object {
            $port   = [regex]::Match($_.Name, 'COM\d+').Value
            $parent = (Get-PnpDeviceProperty -InstanceId $_.PNPDeviceID -KeyName DEVPKEY_Device_Parent).Data
            [pscustomobject]@{
                Port   = $port
                Serial = ($parent -split '\\')[-1]
                Name   = $_.Name
            }
        }
}

# role -> USB serial number, from tools/boards.json
function Get-BoardMap {
    Get-Content (Join-Path $PSScriptRoot 'boards.json') -Raw | ConvertFrom-Json
}
