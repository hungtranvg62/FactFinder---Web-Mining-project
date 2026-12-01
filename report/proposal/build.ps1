# Builds proposal.pdf and architecture_standalone.pdf, then removes the build files.
# Run from this folder:  .\build.ps1
# pdflatex runs twice on purpose: the first pass collects the figure, table and
# citation numbers, the second pass prints them. One pass leaves "??" in the PDF.
Set-Location $PSScriptRoot
foreach ($pass in 1, 2) {
    pdflatex -interaction=nonstopmode -halt-on-error proposal.tex | Out-Null
    if ($LASTEXITCODE -ne 0) { Get-Content proposal.log | Select-String -Pattern "^!" -Context 0, 3; exit 1 }
}
pdflatex -interaction=nonstopmode -halt-on-error architecture_standalone.tex | Out-Null
Get-Content proposal.log | Select-String -Pattern "LaTeX Warning"
Remove-Item -ErrorAction SilentlyContinue *.aux, *.log, *.out
Write-Host "Done: proposal.pdf and architecture_standalone.pdf"
