<#
.SYNOPSIS
    One-time switch-over so the Docker Engine inside WSL can talk to the Unitree G1 over Ethernet.

.DESCRIPTION
    Run once, as administrator, when you are ready (see docker/windows/WINDOWS.md):
      1. %USERPROFILE%\.wslconfig: [wsl2] networkingMode=mirrored  (backup of an existing file: .wslconfig.g1-backup)
      2. Hyper-V firewall (the one that filters WSL traffic) and Windows Defender Firewall: allow inbound
         traffic from the robot network 192.168.123.0/24 (DDS discovery + data, any protocol), all profiles.
      3. Optional (-AdapterName): give that Ethernet adapter the static address 192.168.123.99/24, no gateway.
    Then WSL must restart (wsl --shutdown). That stops Docker Desktop and every WSL distribution, so the
    script only does it with -RestartWsl. Undo everything with disable-robot-network.ps1.

.EXAMPLE
    # PowerShell as administrator, in the repo directory:
    powershell -ExecutionPolicy Bypass -File docker\windows\enable-robot-network.ps1 -AdapterName "Ethernet 5"
    powershell -ExecutionPolicy Bypass -File docker\windows\enable-robot-network.ps1   # lists adapters, no address change
#>
[CmdletBinding()]
param(
    [string]$AdapterName = "",                 # e.g. "Ethernet 5"; see Get-NetAdapter. Empty = do not change any address
    [string]$Address = "192.168.123.99",
    [int]$PrefixLength = 24,
    [string]$RobotSubnet = "192.168.123.0/24",
    [switch]$RestartWsl                        # run wsl --shutdown at the end (stops Docker Desktop and all distributions)
)
$ErrorActionPreference = "Stop"
$WslVmCreatorId = "{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}"   # WSL's Hyper-V VM creator id (Microsoft docs)
$RuleName = "G1-robot-network-WSL"

$principal = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw "Run this in PowerShell as administrator."
}

# ------------------------------------------------------------------ 1. .wslconfig
$cfg = Join-Path $env:USERPROFILE ".wslconfig"
if (Test-Path $cfg) {
    if (-not (Test-Path "$cfg.g1-backup")) { Copy-Item $cfg "$cfg.g1-backup" }
    $lines = [System.Collections.Generic.List[string]](Get-Content $cfg)
} else {
    $lines = [System.Collections.Generic.List[string]]::new()
    New-Item -ItemType File -Path "$cfg.g1-created" -Force | Out-Null     # marker: disable script deletes the file
}
$sectionStart = -1; $sectionEnd = $lines.Count; $keyLine = -1
for ($i = 0; $i -lt $lines.Count; $i++) {
    $l = $lines[$i].Trim()
    if ($l -match '^\[(.+)\]$') {
        if ($sectionStart -ge 0 -and $sectionEnd -eq $lines.Count) { $sectionEnd = $i }
        if ($Matches[1].Trim() -ieq 'wsl2') { $sectionStart = $i; $sectionEnd = $lines.Count }
    } elseif ($sectionStart -ge 0 -and $i -lt $sectionEnd -and $l -match '^networkingMode\s*=') {
        $keyLine = $i
    }
}
if ($keyLine -ge 0)          { $lines[$keyLine] = "networkingMode=mirrored" }
elseif ($sectionStart -ge 0) { $lines.Insert($sectionStart + 1, "networkingMode=mirrored") }
else                         { $lines.Add("[wsl2]"); $lines.Add("networkingMode=mirrored") }
Set-Content -Path $cfg -Value $lines -Encoding ascii
Write-Host "1. $cfg :"; Get-Content $cfg | ForEach-Object { Write-Host "     $_" }

# ------------------------------------------------------------------ 2. firewall
Get-NetFirewallHyperVRule -Name "$RuleName*" -ErrorAction SilentlyContinue | Remove-NetFirewallHyperVRule
New-NetFirewallHyperVRule -Name "$RuleName-in" -DisplayName "G1 robot network -> WSL (DDS)" `
    -Direction Inbound -VMCreatorId $WslVmCreatorId -RemoteAddresses $RobotSubnet -Action Allow -Profiles Any | Out-Null
Get-NetFirewallRule -Name "$RuleName*" -ErrorAction SilentlyContinue | Remove-NetFirewallRule
New-NetFirewallRule -Name "$RuleName-in" -DisplayName "G1 robot network -> WSL (DDS)" `
    -Direction Inbound -RemoteAddress $RobotSubnet -Action Allow -Profile Any | Out-Null
Write-Host "2. Firewall: inbound from $RobotSubnet allowed (Hyper-V rule and Defender rule '$RuleName-in')."

# ------------------------------------------------------------------ 3. adapter address
$wired = Get-NetAdapter -Physical | Where-Object { $_.PhysicalMediaType -eq '802.3' }
if ($AdapterName) {
    $a = Get-NetAdapter -Name $AdapterName
    $existing = Get-NetIPAddress -InterfaceIndex $a.ifIndex -AddressFamily IPv4 -ErrorAction SilentlyContinue |
                Where-Object { $_.IPAddress -eq $Address }
    if (-not $existing) {
        # Record the previous state so disable-robot-network.ps1 can restore it.
        $dhcp = (Get-NetIPInterface -InterfaceIndex $a.ifIndex -AddressFamily IPv4).Dhcp
        Set-Content -Path "$cfg.g1-adapter" -Value "$AdapterName`n$Address`n$dhcp" -Encoding ascii
        Set-NetIPInterface -InterfaceIndex $a.ifIndex -AddressFamily IPv4 -Dhcp Disabled
        New-NetIPAddress -InterfaceIndex $a.ifIndex -IPAddress $Address -PrefixLength $PrefixLength | Out-Null
    }
    Write-Host "3. '$AdapterName' ($($a.InterfaceDescription)): $Address/$PrefixLength, no gateway."
} else {
    Write-Host "3. No adapter address changed. Wired adapters now present:"
    if ($wired) { $wired | ForEach-Object { Write-Host "     '$($_.Name)'  $($_.InterfaceDescription)  [$($_.Status)]" } }
    else { Write-Host "     none (plug in the USB Ethernet adapter, then run again with -AdapterName)" }
    Write-Host "   Set it yourself (Settings > Network > Ethernet > IP assignment: Manual, $Address, mask 255.255.255.0)"
    Write-Host "   or run again with -AdapterName '<name>'."
}

# ------------------------------------------------------------------ 4. restart WSL
if ($RestartWsl) {
    Write-Host "4. wsl --shutdown (Docker Desktop stops; start it again afterwards)"
    wsl.exe --shutdown
} else {
    Write-Host "4. Not restarted yet. When nothing important runs in WSL / Docker Desktop:"
    Write-Host "     wsl --shutdown        then start Docker Desktop again and open Ubuntu-22.04"
}
Write-Host "Then, with the cable plugged in:  wsl -d Ubuntu-22.04 bash docker/windows/check-robot.sh"
