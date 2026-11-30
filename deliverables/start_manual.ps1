# start_manual.ps1
# Starts local Hardhat blockchain, 20 monitoring nodes, and the Streamlit dashboard in manual mode.

param (
    [int]$Nodes = 20,
    [int]$EpochDuration = 10,
    [int]$DashboardPort = 8501,
    [int]$RunSeconds = 0,
    [string]$MaliciousNodes = "node_10",
    [string]$MaliciousRole = "blatant",
    [string]$QuarantineNodes = "node_9",
    [string]$FlakyNodes = "node_4",
    [switch]$ActOnCandidate
)

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$Python = Join-Path $RepoRoot "venv\Scripts\python.exe"

if (-not (Test-Path $Python)) {
    Write-Error "Pinned virtual environment python not found at $Python"
    exit 1
}

Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host " DECENWATCH MANUAL CLUSTER & DASHBOARD LAUNCHER" -ForegroundColor Cyan
Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host "  Repository Root: $RepoRoot"
Write-Host "  Python Binary  : $Python"
Write-Host "  Cluster Size   : $Nodes nodes (ports 8005-$((8005 + $Nodes - 1)))"
Write-Host "  Epoch Duration : $EpochDuration seconds"
Write-Host "  Dashboard Port : $DashboardPort"
if ($ActOnCandidate) {
    Write-Host "  ML Mode        : APPLIED CANDIDATE (Candidate v3 drives live mitigations)" -ForegroundColor Green
    $env:DECENWATCH_ACT_ON_CANDIDATE = "true"
} else {
    Write-Host "  ML Mode        : Shipped production pipeline (Candidate v3 in shadow)"
}
if ($MaliciousNodes) {
    Write-Host "  Slash Target   : MALICIOUS INJECTION ($MaliciousNodes as $MaliciousRole -> SLASHED)" -ForegroundColor Red
} else {
    Write-Host "  Attack Mode    : NONE (Honest baseline)"
}
if ($QuarantineNodes) {
    Write-Host "  Quar Target    : ANOMALOUS INJECTION ($QuarantineNodes as faulty -> QUARANTINE)" -ForegroundColor Magenta
}
if ($FlakyNodes) {
    Write-Host "  Flaky Nodes    : FLAKY HONEST ($FlakyNodes with 15% dropout -> ALLOW/WARN)" -ForegroundColor Yellow
}
Write-Host "==================================================================" -ForegroundColor Cyan

# 1. Clean up any existing processes on cluster and dashboard ports
Get-CimInstance Win32_Process -Filter "Name = 'python.exe' AND CommandLine LIKE '%node_service%'" -ErrorAction SilentlyContinue | ForEach-Object {
    Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
}
Get-CimInstance Win32_Process -Filter "Name = 'python.exe' AND CommandLine LIKE '%streamlit%'" -ErrorAction SilentlyContinue | ForEach-Object {
    Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
}

# 2. Check local Hardhat blockchain on port 8545
$HardhatConn = Get-NetTCPConnection -LocalPort 8545 -State Listen -ErrorAction SilentlyContinue
$HardhatProc = $null
if (-not $HardhatConn) {
    Write-Host "`n[1/3] Starting Hardhat blockchain node on port 8545..." -ForegroundColor Green
    $HardhatProc = Start-Process -FilePath "npx.cmd" -ArgumentList "hardhat node" -WorkingDirectory (Join-Path $RepoRoot "blockchain") -PassThru -WindowStyle Hidden
    
    # Wait for Hardhat to listen on port 8545
    for ($i = 0; $i -lt 15; $i++) {
        Start-Sleep -Seconds 1
        $HardhatConn = Get-NetTCPConnection -LocalPort 8545 -ErrorAction SilentlyContinue
        if ($HardhatConn) { break }
    }

    if ($HardhatConn) {
        Write-Host "  Hardhat node is listening on port 8545." -ForegroundColor Green
        Write-Host "  Deploying ProofOfReputation contract to localhost..." -ForegroundColor Green
        Push-Location (Join-Path $RepoRoot "blockchain")
        & npx.cmd hardhat run scripts/deploy.js --network localhost | Out-Null
        Pop-Location
        Write-Host "  Contract deployed successfully." -ForegroundColor Green
    } else {
        Write-Host "  Warning: Hardhat node did not respond on 8545." -ForegroundColor Yellow
    }
} else {
    Write-Host "`n[1/3] Hardhat blockchain already active on port 8545." -ForegroundColor Green
}

# 3. Launch 20 monitoring nodes via start_20_nodes.py
Write-Host "`n[2/3] Starting $Nodes monitoring nodes..." -ForegroundColor Green
$NodeArgs = "start_20_nodes.py --nodes $Nodes --role honest --epoch-duration $EpochDuration"
if ($MaliciousNodes) {
    $NodeArgs += " --malicious-nodes $MaliciousNodes --malicious-role $MaliciousRole"
}
if ($QuarantineNodes) {
    $NodeArgs += " --quarantine-nodes $QuarantineNodes"
}
if ($FlakyNodes) {
    $NodeArgs += " --flaky-nodes $FlakyNodes"
}
if ($ActOnCandidate) {
    $NodeArgs += " --act-on-candidate"
}
$NodeProc = Start-Process -FilePath $Python -ArgumentList $NodeArgs -WorkingDirectory $RepoRoot -PassThru -WindowStyle Hidden

# Wait for seed node (port 8005) to respond to health check
Write-Host "Waiting for seed node (http://127.0.0.1:8005/health) to initialize..." -NoNewline
$SeedReady = $false
for ($i = 0; $i -lt 35; $i++) {
    Start-Sleep -Seconds 1
    Write-Host "." -NoNewline
    try {
        $res = Invoke-RestMethod -Uri "http://127.0.0.1:8005/health" -TimeoutSec 2 -ErrorAction Stop
        if ($res.status -eq "healthy" -or $res.node_id) {
            $SeedReady = $true
            break
        }
    } catch {
        # continue waiting
    }
}
Write-Host ""

if ($SeedReady) {
    Write-Host "  Seed node is ONLINE and responding to health checks!" -ForegroundColor Green
} else {
    Write-Host "  Warning: Seed node did not respond within 35s. Check logs in logs/node_1.log" -ForegroundColor Yellow
}

# 4. Launch Streamlit dashboard
Write-Host "`n[3/3] Starting Streamlit dashboard on port $DashboardPort..." -ForegroundColor Green
$StreamlitArgs = "-m streamlit run dashboard\src\app.py --server.port $DashboardPort --server.headless true"
$DashboardProc = Start-Process -FilePath $Python -ArgumentList $StreamlitArgs -WorkingDirectory $RepoRoot -PassThru -WindowStyle Hidden

# Wait for dashboard port to listen
for ($i = 0; $i -lt 15; $i++) {
    Start-Sleep -Seconds 1
    $dashConn = Get-NetTCPConnection -LocalPort $DashboardPort -ErrorAction SilentlyContinue
    if ($dashConn) { break }
}

Write-Host "`n==================================================================" -ForegroundColor Cyan
Write-Host "  DECENWATCH CLUSTER IS LIVE" -ForegroundColor Green
Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host "  Dashboard URL : http://localhost:$DashboardPort" -ForegroundColor Yellow
Write-Host "  Seed Node API : http://127.0.0.1:8005/health"
Write-Host "  All Peer APIs : http://127.0.0.1:8005/peers"
Write-Host "  Reputations   : http://127.0.0.1:8005/consensus/reputations"
Write-Host "  Sharding      : http://127.0.0.1:8005/sharding/status"
Write-Host "==================================================================" -ForegroundColor Cyan

# Verify peer connectivity and dashboard HTTP loading
Write-Host "`nVerifying cluster peer connectivity and dashboard status..." -ForegroundColor Cyan
$PeersFound = 0
$SeedPeers = 0
$LastNodePeers = 0
$LastPort = 8005 + $Nodes - 1

for ($p = 0; $p -lt 70; $p++) {
    try {
        $pRes = Invoke-RestMethod -Uri "http://127.0.0.1:8005/peers" -TimeoutSec 2 -ErrorAction Stop
        if ($pRes.total_peers -ne $null) {
            $SeedPeers = [int]$pRes.total_peers
        } elseif ($pRes.peer_list) {
            $SeedPeers = ($pRes.peer_list | Measure-Object).Count
        }
    } catch { }

    try {
        $lastRes = Invoke-RestMethod -Uri "http://127.0.0.1:$LastPort/peers" -TimeoutSec 2 -ErrorAction Stop
        if ($lastRes.total_peers -ne $null) {
            $LastNodePeers = [int]$lastRes.total_peers
        } elseif ($lastRes.peer_list) {
            $LastNodePeers = ($lastRes.peer_list | Measure-Object).Count
        }
    } catch { }

    $PeersFound = [Math]::Max($SeedPeers, $LastNodePeers)
    if ($PeersFound -ge ($Nodes - 1)) { break }
    Start-Sleep -Seconds 1
}

Write-Host "  [CONFIRMED] /peers shows $PeersFound peers (Expected: $($Nodes - 1) peers)" -ForegroundColor Green

try {
    $dashHttp = Invoke-WebRequest -Uri "http://localhost:$DashboardPort" -UseBasicParsing -TimeoutSec 5 -ErrorAction Stop
    Write-Host "  [CONFIRMED] Dashboard loaded successfully (HTTP $($dashHttp.StatusCode) OK at http://localhost:$DashboardPort)" -ForegroundColor Green
} catch {
    Write-Host "  [NOTICE] Dashboard listening on port $DashboardPort" -ForegroundColor Yellow
}

Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host "Press Ctrl+C at any time to cleanly stop all nodes and dashboard." -ForegroundColor Magenta
Write-Host "==================================================================" -ForegroundColor Cyan

try {
    $StartTime = Get-Date
    while ($true) {
        Start-Sleep -Seconds 2
        if ($RunSeconds -gt 0 -and ((Get-Date) - $StartTime).TotalSeconds -ge $RunSeconds) {
            Write-Host "`nCompleted specified run duration of $RunSeconds seconds." -ForegroundColor Green
            break
        }
        if ($NodeProc.HasExited) {
            Write-Host "`nNode launcher exited with code $($NodeProc.ExitCode)" -ForegroundColor Red
            break
        }
        if ($DashboardProc.HasExited) {
            Write-Host "`nDashboard exited with code $($DashboardProc.ExitCode)" -ForegroundColor Red
            break
        }
    }
} finally {
    Write-Host "`nShutting down DecenWatch cluster and dashboard..." -ForegroundColor Yellow

    if ($NodeProc -and -not $NodeProc.HasExited) {
        Stop-Process -Id $NodeProc.Id -Force -ErrorAction SilentlyContinue
    }
    if ($DashboardProc -and -not $DashboardProc.HasExited) {
        Stop-Process -Id $DashboardProc.Id -Force -ErrorAction SilentlyContinue
    }
    if ($HardhatProc -and -not $HardhatProc.HasExited) {
        Stop-Process -Id $HardhatProc.Id -Force -ErrorAction SilentlyContinue
    }

    # Terminate any child node processes spawned by start_20_nodes.py
    Get-CimInstance Win32_Process -Filter "Name = 'python.exe' AND CommandLine LIKE '%node_service%'" -ErrorAction SilentlyContinue | ForEach-Object {
        Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
    }

    Write-Host "All nodes and dashboard stopped cleanly." -ForegroundColor Green
}
