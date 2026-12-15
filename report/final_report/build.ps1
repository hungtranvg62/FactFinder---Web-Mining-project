# Builds report.pdf and system_standalone.pdf, then removes the build files.
# Run from this folder:  .\build.ps1
# Order: pdflatex, bibtex (references), then pdflatex twice more, so that every
# citation, figure and section number is filled in. Fewer passes leave "??" or "[?]".
Set-Location $PSScriptRoot
function Invoke-Latex($file) {
    pdflatex -interaction=nonstopmode -halt-on-error $file | Out-Null
    if ($LASTEXITCODE -ne 0) {
        Get-Content ($file -replace '\.tex$', '.log') | Select-String -Pattern "^!" -Context 0, 3
        exit 1
    }
}
Invoke-Latex report.tex
bibtex report | Out-Null
Invoke-Latex report.tex
Invoke-Latex report.tex
Invoke-Latex system_standalone.tex
Get-Content report.log | Select-String -Pattern "LaTeX Warning"
Remove-Item -ErrorAction SilentlyContinue *.aux, *.log, *.out, *.bbl, *.blg, sections\*.aux
Write-Host "Done: report.pdf and system_standalone.pdf"
