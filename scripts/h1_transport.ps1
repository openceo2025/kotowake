# H1 transport: post prepared request bodies to a local LLM server, store raw replies.
#
# Runs on Windows because the servers listen on the Windows loopback, which WSL2
# cannot reach. It holds no project logic and reads no gold: each request body is
# sent exactly as `h1_run.py prepare` wrote it, and each reply is appended as-is.
# One request at a time. A reply already stored for an id is never requested again.
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)] [string] $RunDirectory,
    [Parameter(Mandatory = $true)] [string] $Model,
    [Parameter(Mandatory = $true)] [string] $BaseUrl,
    [string[]] $Conditions = @('direct', 'reasoned', 'hybrid', 'hybrid_sentence'),
    [string[]] $Surfaces = @('S0', 'S1'),
    [int] $TimeoutSeconds = 600
)

$ErrorActionPreference = 'Stop'
# `pwsh -File` hands a comma list over as one string; accept both forms.
$Conditions = @($Conditions | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
$Surfaces = @($Surfaces | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
if ($BaseUrl -notmatch '^http://(127\.0\.0\.1|localhost)(:\d+)?$') {
    throw "H1 only talks to a server on this machine; got $BaseUrl"
}
Add-Type -AssemblyName System.Net.Http
$client = [System.Net.Http.HttpClient]::new()
$client.Timeout = [TimeSpan]::FromSeconds($TimeoutSeconds)
$utf8 = [System.Text.UTF8Encoding]::new($false)
$target = Join-Path $RunDirectory "responses\$Model"
New-Item -ItemType Directory -Force -Path $target | Out-Null

foreach ($surface in $Surfaces) {
    foreach ($condition in $Conditions) {
        $requests = Join-Path $RunDirectory "requests-$condition-$surface.jsonl"
        $responses = Join-Path $target "$condition-$surface.jsonl"
        $done = @{}
        if (Test-Path $responses) {
            foreach ($line in [System.IO.File]::ReadLines($responses, $utf8)) {
                if ($line -match '^\{"id":"([^"]+)"') { $done[$Matches[1]] = $true }
            }
        }
        $sent = 0
        foreach ($line in [System.IO.File]::ReadLines($requests, $utf8)) {
            if (-not $line.Trim()) { continue }
            if ($line -notmatch '^\{"id":"([^"]+)","payload":(.*)\}$') { throw "unexpected request line in $requests" }
            $id = $Matches[1]
            $payload = $Matches[2]
            if ($done.ContainsKey($id)) { continue }
            $watch = [System.Diagnostics.Stopwatch]::StartNew()
            try {
                $content = [System.Net.Http.StringContent]::new($payload, $utf8, 'application/json')
                $reply = $client.PostAsync("$BaseUrl/v1/chat/completions", $content).GetAwaiter().GetResult()
                $status = [int] $reply.StatusCode
                $text = $utf8.GetString($reply.Content.ReadAsByteArrayAsync().GetAwaiter().GetResult())
            }
            catch {
                $status = 0
                $text = ConvertTo-Json -InputObject ([string] $_.Exception.Message)
            }
            $watch.Stop()
            $text = ($text -replace "\r?\n", ' ').Trim()
            if (-not ($text.StartsWith('{') -or $text.StartsWith('"'))) {
                $text = ConvertTo-Json -InputObject $text
            }
            $seconds = $watch.Elapsed.TotalSeconds.ToString('F3', [cultureinfo]::InvariantCulture)
            $record = '{"id":"' + $id + '","seconds":' + $seconds + ',"status":' + $status + ',"body":' + $text + '}'
            [System.IO.File]::AppendAllText($responses, $record + "`n", $utf8)
            $sent += 1
        }
        Write-Output "$Model $condition-$surface sent=$sent stored=$($done.Count + $sent)"
    }
}
