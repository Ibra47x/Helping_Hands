<#
  install-local-model.ps1: puts llama.cpp and the Qwen4-35B-A3B 4-bit model on this laptop for Claude's local jobs.

  Runs as the signed-in user. Needs no administrator rights and changes no system setting, PATH, service,
  firewall rule, scheduled task or Claude setting. Everything goes into one folder:
      Documents\Local model\            llama.cpp builds (one folder per version), local.py, harness.py, evalset, config.json, trial files
      Documents\Local model\models\     the model and llama.cpp (or %USERPROFILE%\Local model large files when Documents
                                        syncs to OneDrive, so 33 GB is not uploaded)
      Documents\Claude Archive\Local model log\   the job log local.py writes
  To undo: stop the model (python local.py stop) and delete those folders. Nothing else was changed.

  Every download is checked against its published fingerprint (SHA-256) before it is used.
  usage:  powershell -ExecutionPolicy Bypass -File install-local-model.ps1 [-DryRun] [-SkipTrial]
#>
param([switch]$DryRun, [switch]$SkipTrial)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Build = 'b13369'                                    # llama.cpp release, Dec 16 2026 (Qwen4 support since PR 33626, Dec 3)
$Repo = 'unsloth/Qwen4-35B-A3B-GGUF'
$Quant = 'UD-IQ4_XS'
$Parts = [ordered]@{                                 # fingerprints from the model's Hugging Face file pages
  'Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf' = '9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832'
  'Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf' = '419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4'
}
$Zips = @{                                           # fingerprints from the b13369 release page, read twice on Dec 16 2026
  "llama-$Build-bin-win-cuda-12.4-x64.zip" = '5cea8f6a0bd84b521732a3552a1d9292e7e0abc7ce98a71e9c7fa72dec6af2f1'
  'cudart-llama-bin-win-cuda-12.4-x64.zip' = '8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6'
  "llama-$Build-bin-win-cuda-13.5-x64.zip" = '5932af030b922ec983f390caa1fb6f0ed1b39e56b120f3a6a74c27c8c405c1a2'
  'cudart-llama-bin-win-cuda-13.5-x64.zip' = 'c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba'
}
$Docs = [Environment]::GetFolderPath('MyDocuments')
$Root = Join-Path $Docs 'Local model'
$LogDir = Join-Path $Docs 'Claude Archive\Local model log'
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Report = New-Object System.Collections.Generic.List[string]
function Say($m) { Write-Host $m; $Report.Add($m) }
function Stop-With($m) { Say "STOPPED: $m"; Save-Report; exit 1 }
# Windows PowerShell 5.1 turns a program's stderr line into a script-stopping error when 2>&1 is used with
# ErrorActionPreference Stop, and llama-server prints its version on stderr. Run programs through this instead.
# It also reads the program's output as UTF-8 for the length of the call (local.py writes UTF-8), then puts it back.
function Invoke-Native { $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
  $oldEnc = [Console]::OutputEncoding; try { [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding $false } catch { }
  try { & $args[0] @($args | Select-Object -Skip 1) 2>&1 | ForEach-Object { "$_" } }
  finally { $ErrorActionPreference = $old; try { [Console]::OutputEncoding = $oldEnc } catch { } } }
function Save-Report { if (-not $DryRun) { New-Item -ItemType Directory -Force -Path $Root | Out-Null; $Report | Set-Content -Encoding UTF8 (Join-Path $Root "install report $(Get-Date -Format 'yyyy-MM-dd HHmm').txt") } }

Say "Local model install, $(Get-Date -Format 'yyyy-MM-dd HH:mm')$(if ($DryRun) {' (dry run: nothing is downloaded or written)'})"
Say "Folder: $Root"

# ---------------------------------------------------------------- 1. checks before anything is downloaded
$curl = Join-Path $env:WINDIR 'System32\curl.exe'
if (-not (Test-Path $curl)) { Stop-With 'curl.exe is missing from Windows, so the large model download cannot resume if it breaks.' }
$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if (-not $smi) { Stop-With 'nvidia-smi was not found, so the NVIDIA driver could not be checked.' }
$smiOut = & $smi.Source | Out-String
$gpuName = (& $smi.Source --query-gpu=name,memory.total,driver_version --format=csv,noheader) -join ' '
Say "GPU: $gpuName"
# nvidia-smi's header says "CUDA Version: X" on most drivers and "CUDA UMD Version: X" on some newer ones
$cudaVer = if ($smiOut -match 'CUDA (?:UMD |Driver )?Version:\s*(\d+\.\d+)') { [version]$Matches[1] } else { $null }
if (-not $cudaVer) { Stop-With "Could not read the CUDA version from nvidia-smi. Its first lines were: $(($smiOut -split "`n" | Select-Object -First 4) -join ' | ')" }
Say "Driver supports CUDA $cudaVer"
# The b13369 release has two Windows CUDA builds, 13.5 and 12.4. Use 13.5 only on a driver that reports 13.5 or newer.
# Any other driver from 12.4 up gets the 12.4 build: it carries portable GPU code (up to compute 9.0) that the driver
# compiles for an RTX 50 GPU on the first load, which takes a few extra minutes once and is then kept.
$cuda = if ($cudaVer -ge [version]'13.5') { '13.5' } elseif ($cudaVer -ge [version]'12.4') { '12.4' } else { $null }
if (-not $cuda) { Stop-With "The NVIDIA driver is too old for llama.cpp's CUDA builds (needs CUDA 12.4 or newer). Updating the driver needs an administrator, so this is left for you." }
Say "Using the llama.cpp CUDA $cuda build $Build$(if ($cuda -eq '12.4' -and $cudaVer.Major -ge 13) {' (the 13.5 build needs a driver that reports 13.5; this one reports ' + $cudaVer + ')'})"

$oneDrive = $Docs -match 'OneDrive'
$Big = if ($oneDrive) { Join-Path $env:USERPROFILE 'Local model large files' } else { $Root }
$ModelDir = Join-Path $Big "models\Qwen4-35B-A3B\$Quant"
$Downloads = Join-Path $Big 'downloads'
if ($oneDrive) { Say "Documents syncs to OneDrive, so the model and llama.cpp (about 33 GB) go to $Big instead, where they won't be uploaded. local.py, its settings and the job log stay in $Root." }
$drive = (Get-Item ($(if (Test-Path $ModelDir) { $ModelDir } else { Split-Path -Qualifier $ModelDir }) + '\')).PSDrive
$freeGB = [math]::Round((Get-PSDrive $drive.Name).Free / 1GB, 1)
$haveGB = 0; foreach ($n in $Parts.Keys) { $p = Join-Path $ModelDir $n; if (Test-Path $p) { $haveGB += (Get-Item $p).Length / 1GB } }
$needGB = [math]::Round(34 - $haveGB + 6, 1)           # model, llama.cpp, and room to spare
Say "Free space on $($drive.Name): $freeGB GB (need about $needGB GB)"
if ($freeGB -lt $needGB) { Stop-With "Not enough free space on drive $($drive.Name): $freeGB GB free, about $needGB GB needed." }
$py = $null
foreach ($c in @('py', 'python', 'python3')) { $g = Get-Command $c -ErrorAction SilentlyContinue; if ($g -and $g.Source -notmatch 'WindowsApps') { $py = $g.Source; break } }
if (-not $py) { Stop-With 'Python was not found (local.py needs it). Nothing was downloaded.' }
Say "Python: $py ($((Invoke-Native $py --version) -join ' '))"
$battery = Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue
if ($battery -and $battery.BatteryStatus -ne 2) { Say 'Note: the laptop is on battery. Downloads are fine; local.py will refuse to load the model until it is plugged in.' }
if ($DryRun) { Say 'Dry run finished: all checks passed.'; exit 0 }

New-Item -ItemType Directory -Force -Path $Root, $ModelDir, $LogDir, $Downloads | Out-Null

function Get-File($url, $dest) {
  # resumes a broken download; up to 5 tries with pauses
  & $curl -L --fail --retry 5 --retry-delay 10 --retry-all-errors -C - -o $dest $url
  if ($LASTEXITCODE -ne 0) { Stop-With "Download failed ($LASTEXITCODE): $url" }
}
function Hash($p) { (Get-FileHash -Algorithm SHA256 $p).Hash.ToLower() }

# ---------------------------------------------------------------- 2. llama.cpp (zip from the official GitHub release)
$rel = Invoke-RestMethod "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/$Build" -Headers @{ 'User-Agent' = 'local-model-install' }
$want = @("llama-$Build-bin-win-cuda-$cuda-x64.zip", "cudart-llama-bin-win-cuda-$cuda-x64.zip")
$LlamaDir = Join-Path $Big "llama.cpp $Build cuda $cuda"
$Unpacked = Join-Path $LlamaDir 'both zips checked and unpacked.txt'   # written only once both zips are in, so a stop between them is redone
if (-not (Test-Path $Unpacked) -and (Test-Path $LlamaDir) -and
    (Get-ChildItem -Recurse -Filter 'llama-server.exe' $LlamaDir -ErrorAction SilentlyContinue) -and
    (Get-ChildItem -Recurse -Filter 'cudart64_*.dll' $LlamaDir -ErrorAction SilentlyContinue)) {
  # the Dec 16 install checked both zips before unpacking them but wrote no marker: count it as done
  "Found from the install before this marker existed (both zips were checked then) $(Get-Date -Format 's')" | Set-Content -Encoding UTF8 $Unpacked
}
if (Test-Path $Unpacked) { Say "llama.cpp $Build already unpacked at $LlamaDir" } else {
  New-Item -ItemType Directory -Force -Path $LlamaDir | Out-Null
  foreach ($name in $want) {
    $asset = $rel.assets | Where-Object { $_.name -eq $name }
    if (-not $asset) { Stop-With "The $Build release has no file named $name." }
    $zip = Join-Path $Downloads $name
    if (-not (Test-Path $zip) -or (Get-Item $zip).Length -ne $asset.size) { Say "Downloading $name ($([math]::Round($asset.size/1MB)) MB)"; Get-File $asset.browser_download_url $zip }
    $expected = if ($asset.digest) { $asset.digest -replace '^sha256:', '' } else { $null }
    $got = Hash $zip
    if (-not $expected) { Stop-With "GitHub lists no fingerprint for $name, so it can't be checked." }
    if ($expected -ne $Zips[$name]) { Stop-With "GitHub now lists a different fingerprint for $name ($expected) than the one in this script ($($Zips[$name])). Nothing was unpacked." }
    if ($got -ne $expected) { Remove-Item $zip; Stop-With "$name does not match GitHub's fingerprint (got $got, expected $expected). Deleted the download." }
    Say "Checked $name against its fingerprint: matches"
    Expand-Archive -Force -Path $zip -DestinationPath $LlamaDir
  }
  "$($want -join ', ') checked against their fingerprints and unpacked $(Get-Date -Format 's')" | Set-Content -Encoding UTF8 $Unpacked
}
$server = Get-ChildItem -Recurse -Filter 'llama-server.exe' $LlamaDir | Select-Object -First 1
if (-not $server) { Stop-With 'llama-server.exe was not in the zip.' }
Say ("llama-server: " + ((Invoke-Native $server.FullName --version) -join ' ').Trim())

# ---------------------------------------------------------------- 3. the model (two parts from Hugging Face)
foreach ($n in $Parts.Keys) {
  $dest = Join-Path $ModelDir $n
  if ((Test-Path $dest) -and (Hash $dest) -eq $Parts[$n]) { Say "$n already here and checked"; continue }
  Say "Downloading $n (this is the long part)"
  Get-File "https://huggingface.co/$Repo/resolve/main/$Quant/$n" $dest
  $got = Hash $dest
  if ($got -ne $Parts[$n]) {
    # Never accepted on the download site's word alone: a newer upload is checked by Claude first and its
    # fingerprint written into this script. Until then the file is kept for a look and not used.
    $aside = "$dest.does-not-match-$(Get-Date -Format 'yyyy-MM-dd-HHmmss')"
    Move-Item -LiteralPath $dest -Destination $aside
    Stop-With "$n does not match its fingerprint (got $got, expected $($Parts[$n])). It was kept for a look as $(Split-Path -Leaf $aside) ($([math]::Round((Get-Item -LiteralPath $aside).Length/1GB,1)) GB; delete it once it has been looked at), not used, so a rerun downloads it fresh. If Unsloth re-uploaded it, Claude checks the new upload and updates this script."
  } else { Say "Checked $n against its fingerprint: matches" }
}

# ---------------------------------------------------------------- 4. local.py and its settings
Copy-Item -Force (Join-Path $Here 'local.py') (Join-Path $Root 'local.py')
Copy-Item -Force (Join-Path $Here 'harness.py') (Join-Path $Root 'harness.py')     # the quality loop local.py runs every job through
Copy-Item -Recurse -Force (Join-Path $Here 'evalset') $Root                         # the test cases every rules change must pass
$cfg = [ordered]@{
  server = $server.FullName
  model_file = (Join-Path $ModelDir ($Parts.Keys | Select-Object -First 1))
  model_name = "Qwen4-35B-A3B $Quant"
  installed = (Get-Date -Format 's'); llama_cpp = "$Build cuda $cuda"
}
if ($cuda -eq '12.4') { $cfg.load_timeout_s = 1200 }   # room for the one-time GPU code compile on the first load
$cfgPath = Join-Path $Root 'config.json'
if (Test-Path $cfgPath) { Copy-Item $cfgPath (Join-Path $Root "config before $(Get-Date -Format 'yyyy-MM-dd HHmm').json") }
$cfg | ConvertTo-Json | Set-Content -Encoding UTF8 $cfgPath
Say "Wrote $cfgPath"

# ---------------------------------------------------------------- 5. first run: doctor, then trial jobs
& $py (Join-Path $Root 'local.py') doctor | ForEach-Object { Say $_ }
if ($LASTEXITCODE -ne 0) { Stop-With 'local.py doctor found something to fix (lines marked FIX above).' }
if (-not $SkipTrial) {
  $t = Join-Path $Root 'trial'; New-Item -ItemType Directory -Force -Path $t | Out-Null
  Copy-Item -Force (Join-Path $Here 'trial\*') $t
  Say 'Trial jobs:'
  Invoke-Native $py (Join-Path $Root 'local.py') run --job summarize --task 'List every decision and every open question, one line each.' --in (Join-Path $t 'call notes.md') | ForEach-Object { Say "  $_" }
  Invoke-Native $py (Join-Path $Root 'local.py') run --job extract --task 'From this CSV, list each job with its date, client and total pay.' --fields 'date,client,total' --sum total --in (Join-Path $t 'jobs.csv') | ForEach-Object { Say "  $_" }
  Invoke-Native $py (Join-Path $Root 'local.py') run --job rename-list --task 'Suggest a clear file name for each line, keeping the extension.' --in (Join-Path $t 'file names.txt') | ForEach-Object { Say "  $_" }
  Say 'First test run of the rules (the starting score every later rules change is measured against):'
  Invoke-Native $py (Join-Path $Root 'local.py') eval --last | ForEach-Object { Say "  $_" }
}
Say "Done. Undo: python local.py stop, then delete $Root$(if ($Big -ne $Root) {" and $Big"}) and $LogDir."
Save-Report
