$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$docx = Join-Path $root "DWTS_paper.docx"
$pdf  = Join-Path $root "DWTS_paper.pdf"

if (-not (Test-Path $docx)) {
  throw "Missing DOCX: $docx"
}

try {
  $word = New-Object -ComObject Word.Application
} catch {
  throw "Microsoft Word COM automation is not available. Install Microsoft Word (desktop) or use a TeX distribution to generate PDF."
}

$word.Visible = $false
$word.DisplayAlerts = 0

$doc = $word.Documents.Open([string]$docx)

$wdExportFormatPDF = 17
$doc.ExportAsFixedFormat($pdf, $wdExportFormatPDF)

$doc.Close($false)
$word.Quit()

if (-not (Test-Path $pdf)) {
  throw "Expected PDF not found: $pdf"
}

Write-Host "EXPORTED $pdf"

