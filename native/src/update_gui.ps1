# Embedded at build time. The GUI waits for this process or the handoff event.
param([int]$GuiPid, [long]$Build, [int]$AutoStart)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Add-Type -AssemblyName System.Windows.Forms
$base = 'https://api.github.com/repos/koboshchan/familyforge/releases/latest'
$headers = @{'User-Agent'='FamilyForge-Windows';'Cache-Control'='no-cache'}
$zip = 'familyforge-worker-windows-x64-cuda.zip'
$stage = $null
$moved = @()
$installed = @()
try {
    $parent = Get-Process -Id $GuiPid
    $dir = Split-Path -LiteralPath $parent.Path
    try {
        $release = Invoke-RestMethod -Uri $base -Headers $headers -TimeoutSec 25
    } catch [System.Net.WebException] {
        # Code 3 permits only a cache-verified offline start. Never defer a failed
        # certificate check, an HTTP rejection or a known mandatory update.
        if ($_.Exception.Status.ToString() -in @('NameResolutionFailure','ProxyNameResolutionFailure','ConnectFailure','Timeout','ConnectionClosed','ReceiveFailure','SendFailure')) {
            exit 3
        }
        throw
    }
    if ($null -eq $release.assets) { throw 'Missing release asset list. Retry shortly.' }
    $asset = @($release.assets | Where-Object name -eq $zip)
    # Another platform may ship first. Only a Windows asset can gate Windows.
    if ($asset.Count -eq 0) { exit 0 }
    if ($release.body -notmatch '(?m)^FamilyForge-Build: ([0-9]+)\s*$') {
        throw 'Release metadata is incomplete. Retry shortly.'
    }
    $latest = [long]$Matches[1]
    if ($latest -eq $Build) { exit 0 }
    if ($latest -lt $Build) { throw 'Older metadata returned. Retry shortly.' }
    if ($asset.Count -ne 1 -or $asset[0].digest -notmatch '^sha256:[a-f0-9]{64}$') {
        throw 'Missing release checksum.'
    }
    $url = $asset[0].browser_download_url
    if ($url -notmatch '^https://github\.com/koboshchan/familyforge/releases/download/[\w.-]+/familyforge-worker-windows-x64-cuda\.zip$') {
        throw 'Invalid archive URL.'
    }
    $dialog = New-Object Windows.Forms.Form
    $dialog.Text = 'FamilyForge update required'
    $dialog.StartPosition = 'CenterScreen'
    $dialog.ClientSize = New-Object Drawing.Size(420,140)
    $label = New-Object Windows.Forms.Label
    $label.SetBounds(18,18,384,62)
    $label.Text = ('Build {0} is available. Update the GUI and worker to continue. FamilyForge will verify the download and restart.' -f $latest)
    $button = New-Object Windows.Forms.Button
    $button.Text = 'Update'
    $button.SetBounds(285,88,110,34)
    $button.DialogResult = 'OK'
    $dialog.Controls.AddRange(@($label,$button))
    if ($dialog.ShowDialog() -ne 'OK') { exit 2 }
    $button.Enabled = $false
    $label.Text = 'Downloading and verifying the Windows update...'
    $dialog.Show()
    $dialog.Refresh()
    $stage = Join-Path $dir ('.ff-update-'+[guid]::NewGuid().ToString('N'))
    $backup = Join-Path $stage 'backup'
    $unpack = Join-Path $stage 'new'
    $archive = Join-Path $stage $zip
    New-Item -ItemType Directory -Path $backup -Force | Out-Null
    Invoke-WebRequest -UseBasicParsing -Uri $url -Headers $headers -TimeoutSec 300 -OutFile $archive
    if (('sha256:'+(Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash) -ne $asset[0].digest) {
        throw 'Archive checksum mismatch. No update installed.'
    }
    Expand-Archive -LiteralPath $archive -DestinationPath $unpack
    $marker = (Get-Content -LiteralPath (Join-Path $unpack 'familyforge-build.txt') -Raw).Trim()
    if ($marker -notmatch ('^'+$latest+' [a-f0-9]{40}$') -or !$release.body.Contains($marker.Split(' ')[1])) {
        throw 'Release changed during download. Please retry.'
    }
    $gui = 'familyforge_v3_gui.exe'
    $files = @('familyforge_v3_native.exe','familyforge-build.txt') + @(Get-ChildItem -LiteralPath $unpack -Filter '*.dll' -File | Select-Object -ExpandProperty Name) + @($gui)
    foreach ($name in $files) {
        if (!(Test-Path -LiteralPath (Join-Path $unpack $name) -PathType Leaf)) { throw 'Incomplete update.' }
    }
    $handoff = [Threading.EventWaitHandle]::OpenExisting('Local\FamilyForgeUpdate'+$GuiPid)
    $handoff.Set() | Out-Null
    if (!$parent.WaitForExit(30000)) { throw 'Close FamilyForge and retry.' }
    foreach ($name in $files) {
        $dest = Join-Path $dir $name
        if (Test-Path -LiteralPath $dest) {
            Move-Item -LiteralPath $dest -Destination $backup
            $moved += $name
        }
        Move-Item -LiteralPath (Join-Path $unpack $name) -Destination $dest
        $installed += $name
    }
    $mode = if ($AutoStart) {'--autostart'} else {'--no-autostart'}
    Start-Process -FilePath (Join-Path $dir $gui) -WorkingDirectory $dir -ArgumentList $mode
} catch {
    $reason = $_.Exception.Message
    try {
        foreach ($name in $installed) { Remove-Item -LiteralPath (Join-Path $dir $name) }
        foreach ($name in $moved) { Move-Item -LiteralPath (Join-Path $backup $name) -Destination $dir }
    } catch {
        $reason += ' Restore the previous files from '+$backup
        $stage = $null
    }
    [Windows.Forms.MessageBox]::Show($reason+' Work is blocked. Retry or install from https://github.com/koboshchan/familyforge/releases/latest','FamilyForge update') | Out-Null
    exit 1
} finally {
    if ($stage -and (Test-Path -LiteralPath $stage)) {
        Remove-Item -LiteralPath $stage -Recurse -Force -ErrorAction SilentlyContinue
    }
}
exit 2
