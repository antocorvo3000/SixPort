# Launcher: a window before the game to choose the resolution the scene is drawn at (the picture always
# goes out at 4K, menus and text drawn at 4K by the title itself), then one button that prepares the
# shaders if the build changed, warms the pipeline book, and starts the game.
#   powershell -ExecutionPolicy Bypass -File launcher.ps1
# Everything is looked for in the launcher's own folder: background.jpg (or .png) for the window,
# victory.exe, and the game (shaders.rpf and its executable). launcher.json, next to it or in
# %LOCALAPPDATA%\victory, may name other places (victory, gameDir, exe, cacheDir, dataDir).
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
[System.Windows.Forms.Application]::EnableVisualStyles()

$here = $PSScriptRoot
$repo = Split-Path $here -Parent
$dataRoot = Join-Path $env:LOCALAPPDATA 'victory'
New-Item -ItemType Directory -Force $dataRoot | Out-Null
$configPath = @((Join-Path $here 'launcher.json'), (Join-Path $dataRoot 'launcher.json')) | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $configPath) { $configPath = Join-Path $dataRoot 'launcher.json' }

$config = [ordered]@{ resolution = '1920x1080'; preparedFor = ''; warmedBookFor = ''; victory = ''; gameDir = ''; exe = ''; cacheDir = ''; dataDir = '' }
if (Test-Path $configPath) {
    try { (Get-Content $configPath -Raw | ConvertFrom-Json).PSObject.Properties | ForEach-Object { $config[$_.Name] = $_.Value } } catch {}
}
function Save-Config { $config | ConvertTo-Json | Set-Content $configPath -Encoding utf8 }

# Where things are: the launcher's folder first, then launcher.json.
$victory = @((Join-Path $here 'victory.exe'), $config.victory, (Join-Path $repo 'target\release\victory.exe')) | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
$gameDir = @($here, $config.gameDir) | Where-Object { $_ -and (Test-Path (Join-Path $_ 'shaders.rpf')) } | Select-Object -First 1
$exe = if ($config.exe -and (Test-Path $config.exe)) { $config.exe } else {
    Get-ChildItem $here -Filter '*.exe' -ErrorAction SilentlyContinue | Where-Object { $_.Name -ne 'victory.exe' } | Select-Object -First 1 -ExpandProperty FullName
}
$cacheDir = if ($config.cacheDir) { $config.cacheDir } else { Join-Path $dataRoot 'cache' }
$cacheDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($cacheDir)

# The settings the game is played with (README.md, "Play").
function Set-RunEnvironment {
    Get-ChildItem Env:VICTORY_* | Remove-Item
    $skip = @((Join-Path $here 'skip-amd.txt'), (Join-Path $repo 'docs\skip-amd.txt')) | Where-Object { Test-Path $_ } | Select-Object -First 1
    if ($skip) { $env:VICTORY_SKIP_PIPELINES = (Get-Content $skip -Raw).Trim() }
    $env:VICTORY_LATE_WAIT = '1'
    $env:VICTORY_WIDE_BACK = '1'
    $env:VICTORY_PIPELINE_WAIT_MS = '24'
    $env:VICTORY_RELAY_COPY_QUEUE = '0'
    $env:VICTORY_D3D12_DRED = '1'
    $env:VICTORY_SMEM_VECTOR_LOAD = '1'
    $env:VICTORY_OPT_HOST_TABLES_PURE = '1'
    $env:VICTORY_GAME_DIR = $gameDir
    $env:VICTORY_TITLE_DIR = $gameDir
    $env:VICTORY_PIPELINE_BOOK = '1'
    # kl168: the placed heap mirror 33 -> 29 ms a frame, the picture the same.
    $env:VICTORY_MIRROR_LEAN = '1'
    # kl169b: 9.4 fps against 8.3 in the same cell, the picture the same;
    # card setup 7.2 -> 2.0 ms and refresh 71 -> 48-61 ms a frame.
    $env:VICTORY_FLUSH_JOIN = '1'
    $env:VICTORY_ASK_ONCE_LEAN = '1'
    $env:VICTORY_STALE_SCAN_LEAN = '1'
    $env:VICTORY_CARD_SETUP_LEAN = '1'
    $env:VICTORY_GUARD_ANSWER_FAST = '1'
    # kl173b: 10.2 fps against 9.4 in the same cell, the picture the same,
    # no device hang since gathered refreshes register for lean card uploads.
    $env:VICTORY_REFRESH_COPY_FAST = '1'
    # kl177: holes in placeholder reservations kept until the runtime tells,
    # so clean views go by their bits: refresh 69 -> 40 ms a frame on the
    # submitting thread, guard askings 1196 -> 152, the picture the same.
    $env:VICTORY_ABSENT_ONCE = '1'
    $env:VICTORY_ABSENT_MS = 'told'
    # kl180: the title's lists on the card 58 -> 50 ms a frame (shadow mesh
    # 3.4 -> 1.2 ms), the picture the same. The shader cache is keyed by them.
    $env:VICTORY_SMEM_CBV_ROWS = '1'
    $env:VICTORY_MESH_EXCHANGE_BATCH = '1'
    $env:VICTORY_MESH_EXCHANGE_SLOTS = '1'
    # Pipelines no earlier run created are made while the world loads, not
    # at their first draw; mesh pipelines with blending on integer targets
    # are no longer refused by the host.
    $env:VICTORY_PIPELINE_ALL_EARLY = '1'
    $env:VICTORY_MESH_REFUSED_FIX = '1'
    # kl191: the stand-in ambient light reaches a typeless light texture too:
    # without it whatever the sun does not reach was black (eye sockets).
    $env:VICTORY_AMBIENT_TYPELESS = '1'
    # kl194: card copies staged through pooled uploads, no permanent twin in the
    # PC's memory: the game's peak 28.8-29.9 -> 27.5 GB, the picture the same.
    $env:VICTORY_CARD_STAGING_LEAN = '1'
    # kl122: 5.5 fps against 5.1, the picture the same; the heap-slot lock
    # waits gone (7,200 a frame, 55 ms). TABLE_STRIDES changes the translation.
    foreach ($k in 'SELECTED_HEAP_BUFFERS', 'HEAP_BUFFER_DELTA', 'TABLE_STRIDES', 'REFRESH_RANGED', 'LIGHT_REFRESH',
        'HEAP_PENDING_BUFFER_REUSE', 'HEAP_WIDE_MADE_LOCKS', 'CARD_FETCH_PAGES', 'SKIP_WC_BACK',
        'TEXTURE_POOL', 'UPLOAD_AHEAD', 'TEXTURE_NO_WC_HASH', 'CARD_ROOM_CAP',
        'TEXTURE_HASH_ONCE', 'TEXTURE_DUE_RANGE', 'TEXTURE_HASH_BEHIND', 'TEXTURE_VIEW_GUARDS', 'GUARDS_SHARED_LOOKS') { Set-Item "env:VICTORY_$k" '1' }
    # kl134: title buffers of 64 KiB and more in the card's memory (4 GB of them at most), not read by the
    # card over the bus from the PC's: the title's own card time 104-110 -> 77-88 ms a frame, 4.8 -> 6.6 fps.
    $env:VICTORY_CARD_BUFFERS_MIN_KB = '1'; $env:VICTORY_CARD_BUFFERS_MB = '4096'
    # kl136: the title's windows (vertices, indices, constants of its own allocator) in the card's memory too.
    $env:VICTORY_CARD_WINDOWS_MB = '4096'
    # kl149: no title memory in place (port 1 and windows in place off): everything the title uses is in
    # the card's memory; the one settle a frame (a copy read through another host copy) gone, the
    # card waited for 48 -> 26-31 ms a frame.
    $env:VICTORY_PORT_CONSTANTS = '0'; $env:VICTORY_INPLACE = '0'; $env:VICTORY_RELAY = '2'; $env:VICTORY_CARD_STEPS = '2'
    $env:VICTORY_NESTED_ONE_COPY = '2'
    # kl160: indirect argument clamps batched, dispatches in two parts too: 3,046 clamps and 6,092 UAV
    # barriers a frame -> 161; the title's card time 82 -> 65 ms, 9.1 fps.
    $env:VICTORY_INDIRECT_BATCH = '2'; $env:VICTORY_INDIRECT_PARTS_BATCH = '1'
    foreach ($k in 'SKIP_WC_PIECES', 'CARD_STEPS_MIRRORS', 'CARD_STEPS_WRITABLE_MIRRORS',
        'CARD_PAGE_HASH_STRIPES', 'STALE_PRECISE_RETRY', 'ABSENT_FRAME', 'PUBLISH_SHARED', 'HOLES_UNLOCKED', 'CARD_LEFT_UNCOMPARED',
        'STALE_CARD_UPLOAD', 'STALE_DIFF', 'STALE_CARD_PRIVATE_SOURCE', 'STALE_CARD_ALIASES', 'STALE_CARD_MORE_PATCHES') { Set-Item "env:VICTORY_$k" '1' }
    $env:VICTORY_CACHE_DIR = $cacheDir
    if ($config.dataDir) { $env:VICTORY_DATA_DIR = $config.dataDir }
}

# What the shader cache was prepared for: this build of victory.exe.
function Get-BuildStamp {
    if (-not $victory) { return '' }
    $f = Get-Item $victory
    "$($f.Length)-$($f.LastWriteTimeUtc.Ticks)"
}

function Get-BookStamp {
    $f = Get-Item -LiteralPath (Join-Path $cacheDir 'pipelines\known-pipelines.bin') -ErrorAction SilentlyContinue
    if ($f) { "$($f.Length)-$($f.LastWriteTimeUtc.Ticks)" } else { 'empty' }
}

$pink = [System.Drawing.Color]::FromArgb(255, 236, 58, 140)
$violet = [System.Drawing.Color]::FromArgb(255, 92, 52, 168)
$idle = [System.Drawing.Color]::FromArgb(255, 40, 26, 72)
$white = [System.Drawing.Color]::White

$form = New-Object System.Windows.Forms.Form
$form.Text = 'Grand Theft Auto VI'
$form.ClientSize = New-Object System.Drawing.Size(1280, 720)
$form.FormBorderStyle = 'FixedSingle'
$form.MaximizeBox = $false
$form.StartPosition = 'CenterScreen'
$form.BackColor = $violet
$form.GetType().GetProperty('DoubleBuffered', [System.Reflection.BindingFlags]'NonPublic,Instance').SetValue($form, $true, $null)

# The background as it is (no filter over it), scaled to cover the window.
$picture = @('background.jpg', 'background.png') | ForEach-Object { Join-Path $here $_ } | Where-Object { Test-Path $_ } | Select-Object -First 1
if ($picture) {
    $source = [System.Drawing.Image]::FromFile($picture)
    $canvas = New-Object System.Drawing.Bitmap($form.ClientSize.Width, $form.ClientSize.Height)
    $g = [System.Drawing.Graphics]::FromImage($canvas)
    $g.InterpolationMode = 'HighQualityBicubic'
    $scale = [Math]::Max($canvas.Width / $source.Width, $canvas.Height / $source.Height)
    $w = $source.Width * $scale; $h = $source.Height * $scale
    $g.DrawImage($source, ($canvas.Width - $w) / 2, ($canvas.Height - $h) / 2, $w, $h)
    $g.Dispose(); $source.Dispose()
    $form.BackgroundImage = $canvas
    $form.BackgroundImageLayout = 'None'
}

# A solid, rounded button with a white border, drawn by hand so it stands apart from the picture.
function New-Pill($text, $x, $y, $w, $h, $size) {
    $b = New-Object System.Windows.Forms.Label
    $b.Text = $text
    $b.Location = New-Object System.Drawing.Point($x, $y); $b.Size = New-Object System.Drawing.Size($w, $h)
    $b.BackColor = [System.Drawing.Color]::Transparent; $b.Cursor = 'Hand'
    $b.Font = New-Object System.Drawing.Font('Segoe UI Black', $size)
    $b.Tag = @{ fill = $idle; lit = $false; hover = $false }
    $b.Add_Paint({
        param($s, $e)
        $g = $e.Graphics; $g.SmoothingMode = 'AntiAlias'; $g.TextRenderingHint = 'AntiAliasGridFit'
        $r = New-Object System.Drawing.Rectangle(2, 2, ($s.Width - 5), ($s.Height - 5))
        $radius = [Math]::Min(18, [int]($r.Height / 2))
        $path = New-Object System.Drawing.Drawing2D.GraphicsPath
        $path.AddArc($r.X, $r.Y, 2 * $radius, 2 * $radius, 180, 90)
        $path.AddArc($r.Right - 2 * $radius, $r.Y, 2 * $radius, 2 * $radius, 270, 90)
        $path.AddArc($r.Right - 2 * $radius, $r.Bottom - 2 * $radius, 2 * $radius, 2 * $radius, 0, 90)
        $path.AddArc($r.X, $r.Bottom - 2 * $radius, 2 * $radius, 2 * $radius, 90, 90)
        $path.CloseFigure()
        $fill = $s.Tag.fill
        if ($s.Tag.hover -and -not $s.Tag.lit) { $fill = [System.Windows.Forms.ControlPaint]::Light($fill, 0.3) }
        if (-not $s.Enabled) { $fill = [System.Drawing.Color]::FromArgb(200, 70, 60, 90) }
        $g.FillPath((New-Object System.Drawing.SolidBrush($fill)), $path)
        $g.DrawPath((New-Object System.Drawing.Pen($white, 3)), $path)
        $format = New-Object System.Drawing.StringFormat
        $format.Alignment = 'Center'; $format.LineAlignment = 'Center'
        $g.DrawString($s.Text, $s.Font, (New-Object System.Drawing.SolidBrush($white)), (New-Object System.Drawing.RectangleF(0, 0, $s.Width, $s.Height)), $format)
    })
    $b.Add_MouseEnter({ param($s) $s.Tag.hover = $true; $s.Invalidate() })
    $b.Add_MouseLeave({ param($s) $s.Tag.hover = $false; $s.Invalidate() })
    $form.Controls.Add($b); $b
}

# The scene's resolution: three pills, the chosen one pink. The output stays 4K; the title's own
# upscaler brings the scene up to it (VICTORY_RENDER_SCALE), and draws menus, text and HUD at 4K.
$resButtons = @{}
$x = 60
foreach ($res in '3840x2160', '2560x1440', '1920x1080') {
    $label = switch ($res) { '3840x2160' { '4K' } '2560x1440' { '1440p' } default { 'FULL HD' } }
    $b = New-Pill $label $x 552 150 56 15
    $b.Tag.res = $res
    $b.Add_Click({ param($s, $e) $config.resolution = $s.Tag.res; Save-Config; Update-Resolution })
    $resButtons[$res] = $b
    $x += 166
}
function Update-Resolution {
    foreach ($k in $resButtons.Keys) {
        $b = $resButtons[$k]
        $b.Tag.lit = ($k -eq $config.resolution)
        $b.Tag.fill = if ($b.Tag.lit) { $pink } else { $idle }
        $b.Invalidate()
    }
}
if (-not $resButtons.ContainsKey([string]$config.resolution)) { $config.resolution = '1920x1080' }
Update-Resolution

$play = New-Pill 'GIOCA' 60 624 482 70 24
$play.Tag.fill = $pink; $play.Tag.lit = $true

# State, on a pill of its own so it reads over the picture.
$status = New-Object System.Windows.Forms.Label
$status.Location = New-Object System.Drawing.Point(560, 640); $status.AutoSize = $true; $status.Visible = $false
$status.BackColor = $idle; $status.ForeColor = $white; $status.Padding = New-Object System.Windows.Forms.Padding(12, 8, 12, 8)
$status.Font = New-Object System.Drawing.Font('Segoe UI Semibold', 12)
$form.Controls.Add($status)
function Show-State($text) { $status.Text = $text; $status.Visible = [bool]$text; [System.Windows.Forms.Application]::DoEvents() }

function Test-Ready {
    if (-not $victory) { [System.Windows.Forms.MessageBox]::Show('victory.exe non trovato accanto al launcher.'); return $false }
    if (-not $gameDir) { [System.Windows.Forms.MessageBox]::Show('I file del gioco (shaders.rpf) non sono accanto al launcher.'); return $false }
    if (-not $exe) { [System.Windows.Forms.MessageBox]::Show("L'eseguibile del gioco non e' accanto al launcher."); return $false }
    $true
}

function Invoke-PreparationStep($label, [string[]]$arguments, [int]$limitSeconds = 0) {
    $job = Start-Process $victory -ArgumentList $arguments -PassThru -WindowStyle Hidden -ErrorAction Stop
    $began = Get-Date
    while (-not $job.HasExited) {
        Show-State ("$label... {0:mm\:ss}" -f ((Get-Date) - $began))
        if ($limitSeconds -gt 0 -and ((Get-Date) - $began).TotalSeconds -gt $limitSeconds) {
            Stop-Process -Id $job.Id -Force -ErrorAction SilentlyContinue
            $job.WaitForExit()
            return $false
        }
        Start-Sleep -Milliseconds 250
    }
    $job.WaitForExit()
    if ($job.ExitCode -ne 0) { Show-State "Preparazione non riuscita (codice $($job.ExitCode))."; return $false }
    $true
}

function Invoke-Prepare($buildStamp, $bookStamp) {
    Set-RunEnvironment
    $play.Enabled = $false; foreach ($b in $resButtons.Values) { $b.Enabled = $false }
    try {
        if ($config.preparedFor -ne $buildStamp) {
            # After a new build the pack's completion list is out of date.
            $listed = Join-Path $cacheDir 'pipelines\prebuilt-pipelines.txt'
            if (Test-Path -LiteralPath $listed) { Remove-Item -LiteralPath $listed -ErrorAction Stop }
            # Some pack records reference containers embedded in the title executable.
            $sources = @("`"$(Join-Path $gameDir 'shaders.rpf')`"", "`"$exe`"")
            if (-not (Invoke-PreparationStep 'Preparo gli shader' (@('translate', '--cache', '--pipelines', '--jobs', "$([Environment]::ProcessorCount)") + $sources))) { return $false }
            # The pipelines of the skip list take the driver minutes and much
            # memory: made alone, once, into the library; a run only loads
            # them. Not made in time: the game runs without them, as before.
            if ($env:VICTORY_SKIP_PIPELINES) {
                $env:VICTORY_MAKE_SLOW = '1'
                $env:VICTORY_TRANSLATE_ONLY = (($env:VICTORY_SKIP_PIPELINES -split '[\s,]+') | Where-Object { $_ }) -join ','
                try { [void](Invoke-PreparationStep 'Preparo gli shader lenti' (@('translate', '--cache', '--pipelines', '--jobs', '1') + $sources) 600) }
                finally { Remove-Item Env:VICTORY_MAKE_SLOW, Env:VICTORY_TRANSLATE_ONLY -ErrorAction SilentlyContinue }
            }
            $config.preparedFor = $buildStamp
            $config.warmedBookFor = ''
            Save-Config
        }
        if (-not (Invoke-PreparationStep 'Preparo le pipeline' @('warm'))) { return $false }
        $config.warmedBookFor = $bookStamp
        Save-Config
        $true
    } catch {
        Show-State "Preparazione non riuscita: $($_.Exception.Message)"
        $false
    } finally {
        $play.Enabled = $true; foreach ($b in $resButtons.Values) { $b.Enabled = $true }
    }
}

$play.Add_Click({
    if (-not $play.Enabled -or -not (Test-Ready)) { return }
    $buildStamp = Get-BuildStamp
    $bookStamp = Get-BookStamp
    if ($config.preparedFor -ne $buildStamp -or $config.warmedBookFor -ne $bookStamp) {
        if (-not (Invoke-Prepare $buildStamp $bookStamp)) { return }
    }
    Set-RunEnvironment
    # 4K: the scene at full size; 1440p: the title's own choice on Series X (2/3); Full HD: half.
    switch ($config.resolution) {
        '3840x2160' { $env:VICTORY_RENDER_SCALE = '1.0' }
        '1920x1080' { $env:VICTORY_RENDER_SCALE = '0.5' }
    }
    Show-State 'Avvio...'
    Start-Process $victory -ArgumentList 'run', "`"$exe`"", '--execute' -WorkingDirectory $dataRoot
    $form.Close()
})

# VICTORY_LAUNCHER_PICTURE=<file.png>: the window drawn into a picture, not shown (to look at it).
if ($env:VICTORY_LAUNCHER_PICTURE) {
    $form.Show(); [System.Windows.Forms.Application]::DoEvents()
    $bmp = New-Object System.Drawing.Bitmap($form.Width, $form.Height)
    $form.DrawToBitmap($bmp, (New-Object System.Drawing.Rectangle(0, 0, $form.Width, $form.Height)))
    $bmp.Save($env:VICTORY_LAUNCHER_PICTURE); $form.Close()
} else {
    [void]$form.ShowDialog()
}
