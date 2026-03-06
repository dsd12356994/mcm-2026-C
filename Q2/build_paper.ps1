$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$tex = Join-Path $root "DWTS_paper.tex"
$docxBase = Join-Path $root "DWTS_paper.docx"
$pdf = Join-Path $root "DWTS_paper.pdf"

# Ensure TLS 1.2 for GitHub downloads (Windows PowerShell compatibility)
try {
  [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor 3072
} catch {
  # ignore
}

if (-not (Test-Path $tex)) {
  throw "Missing LaTeX source: $tex"
}

if (-not (Get-Command pandoc -ErrorAction SilentlyContinue)) {
  throw "pandoc not found in PATH."
}

function Get-AvailablePath([string]$path) {
  if (-not (Test-Path $path)) { return $path }
  $dir = Split-Path -Parent $path
  $name = [System.IO.Path]::GetFileNameWithoutExtension($path)
  $ext = [System.IO.Path]::GetExtension($path)
  for ($k=2; $k -lt 1000; $k++) {
    $alt = Join-Path $dir ("{0}_v{1}{2}" -f $name, $k, $ext)
    if (-not (Test-Path $alt)) { return $alt }
  }
  return (Join-Path $dir ("{0}_v9999{1}" -f $name, $ext))
}

$docx = Get-AvailablePath $docxBase
Write-Host "Generating Word: $docx"
pandoc $tex -s -o $docx
if ($LASTEXITCODE -ne 0 -or -not (Test-Path $docx)) {
  throw "pandoc failed to generate DOCX (file may be locked). Close Word and re-run."
}

$pdflatex = Get-Command pdflatex -ErrorAction SilentlyContinue
if ($null -eq $pdflatex) {
  # Use a portable LaTeX compiler: tectonic (single EXE)
  # Prefer the repo-local conda environment (writable) if present:
  $tectExe = Join-Path $root ".tools\\texenv\\Library\\bin\\tectonic.exe"
  if (-not (Test-Path $tectExe)) {
    # Fallback: try download tectonic from GitHub releases into .tools/tectonic/
    $toolsDir = Join-Path $root ".tools"
    $tectDir = Join-Path $toolsDir "tectonic"
    $tectExe = Join-Path $tectDir "tectonic.exe"
    New-Item -ItemType Directory -Force -Path $tectDir | Out-Null

    if (-not (Test-Path $tectExe)) {
      Write-Host "pdflatex not found. Downloading portable tectonic..."
      # Query GitHub latest release and download the Windows MSVC zip
      $api = "https://api.github.com/repos/tectonic-typesetting/tectonic/releases/latest"
      $release = Invoke-RestMethod -Uri $api -Headers @{ "User-Agent" = "DWTS-build-script" }
      $asset = $release.assets | Where-Object { $_.name -match "windows" -and $_.name -match "msvc" -and $_.name -match "\.zip$" } | Select-Object -First 1
      if ($null -eq $asset) { throw "Could not find a Windows tectonic zip asset in latest release." }
      $zipPath = Join-Path $tectDir $asset.name
      Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $zipPath
      Expand-Archive -Path $zipPath -DestinationPath $tectDir -Force
      Remove-Item $zipPath -Force

      # Find tectonic.exe inside extracted folder(s)
      $found = Get-ChildItem -Path $tectDir -Recurse -Filter "tectonic.exe" | Select-Object -First 1
      if ($null -eq $found) { throw "tectonic.exe not found after extracting archive." }
      if ($found.FullName -ne $tectExe) { Copy-Item $found.FullName $tectExe -Force }
    }
  }

  Write-Host "Generating PDF via tectonic: $pdf"
  & $tectExe --outdir $root "DWTS_paper.tex" | Out-Host
  if (-not (Test-Path $pdf)) {
    throw "Expected PDF not found after tectonic compilation: $pdf"
  }
  Write-Host "Done."
  exit 0
}

Write-Host "Generating PDF: $pdf"
pdflatex -interaction=nonstopmode -halt-on-error DWTS_paper.tex | Out-Host
pdflatex -interaction=nonstopmode -halt-on-error DWTS_paper.tex | Out-Host

if (-not (Test-Path $pdf)) {
  throw "Expected PDF not found after compilation: $pdf"
}

Write-Host "Done."

