param(
    [string]$Prompt = "",
    [int]$MaxTokens = 160,
    [switch]$Greedy,
    [switch]$Think,
    [switch]$ForceStreaming
)

$base = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = Join-Path $base ".venv\Scripts\python.exe"
$script = Join-Path $base "chat_vida_v3.py"

$cmdArgs = @("-u", $script, "--max-new-tokens", $MaxTokens)
if ($Prompt -ne "") { $cmdArgs += @("--prompt", $Prompt) }
if ($Greedy) { $cmdArgs += "--greedy" }
if ($Think) { $cmdArgs += "--think" }
if ($ForceStreaming) { $cmdArgs += "--force-streaming" }

& $py @cmdArgs
