<#
.SYNOPSIS
    Undoes enable-robot-network.ps1: WSL back to NAT networking, firewall rules removed, adapter address restored.

.DESCRIPTION
    Run as administrator:
      powershell -ExecutionPolicy Bypass -File docker\windows\disable-robot-network.ps1 [-RestartWsl]
    The networking change takes effect after wsl --shutdown (stops Docker Desktop and all distributions).
#>
[CmdletBinding()]
param([switch]$RestartWsl)
$ErrorActionPreference = "Stop"
$RuleName = "G1-robot-network-WSL"

$principal = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw "Run this in PowerShell as administrator."
}

# ------------------------------------------------------------------ 1. .wslconfig
$cfg = Join-Path $env:USERPROFILE ".wslconfig"
if (Test-Path "$cfg.g1-created") {
    Remove-Item $cfg -ErrorAction SilentlyContinue
    Remove-Item "$cfg.g1-created"
    Write-Host "1. $cfg removed (it did not exist before)."
} elseif (Test-Path "$cfg.g1-backup") {
    Move-Item "$cfg.g1-backup" $cfg -Force
    Write-Host "1. $cfg restored from backup."
} elseif (Test-Path $cfg) {
    (Get-Content $cfg) | Where-Object { $_ -notmatch '^\s*networkingMode\s*=\s*mirrored\s*$' } |
        Set-Content -Path $cfg -Encoding ascii
    Write-Host "1. networkingMode=mirrored removed from $cfg."
} else {
    Write-Host "1. No $cfg, nothing to do."
}

# ------------------------------------------------------------------ 2. firewall
Get-NetFirewallHyperVRule -Name "$RuleName*" -ErrorAction SilentlyContinue | Remove-NetFirewallHyperVRule
Get-NetFirewallRule -Name "$RuleName*" -ErrorAction SilentlyContinue | Remove-NetFirewallRule
Write-Host "2. Firewall rules '$RuleName-in' removed."

# ------------------------------------------------------------------ 3. adapter address
if (Test-Path "$cfg.g1-adapter") {
    $name, $addr, $dhcp = Get-Content "$cfg.g1-adapter"
    $a = Get-NetAdapter -Name $name -ErrorAction SilentlyContinue
    if ($a) {
        Remove-NetIPAddress -InterfaceIndex $a.ifIndex -IPAddress $addr -Confirm:$false -ErrorAction SilentlyContinue
        if ($dhcp -eq "Enabled") { Set-NetIPInterface -InterfaceIndex $a.ifIndex -AddressFamily IPv4 -Dhcp Enabled }
        Write-Host "3. '$name': $addr removed, DHCP $dhcp."
    } else {
        Write-Host "3. Adapter '$name' not present; remove $addr from it by hand when it is plugged in."
    }
    Remove-Item "$cfg.g1-adapter"
} else {
    Write-Host "3. No adapter address was set by the enable script."
}

if ($RestartWsl) { wsl.exe --shutdown; Write-Host "4. WSL stopped. Start Docker Desktop again." }
else { Write-Host "4. Takes effect after: wsl --shutdown  (then start Docker Desktop again)" }
