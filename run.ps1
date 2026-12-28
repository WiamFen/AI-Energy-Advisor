# Lance le serveur complet (API energie + avatar + chat) sur http://127.0.0.1:8000/avatar
# Usage :  powershell -ExecutionPolicy Bypass -File .\run.ps1
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

# 1. Ollama (LLM local pour les reponses documentaires) ----------------------
function Test-Ollama {
    try {
        $r = Invoke-WebRequest -Uri "http://localhost:11434/api/tags" -UseBasicParsing -TimeoutSec 3
        return $r.StatusCode -eq 200
    } catch { return $false }
}

if (-not (Test-Ollama)) {
    $ollama = Get-Command ollama -ErrorAction SilentlyContinue
    if ($ollama) {
        Write-Host "Demarrage d'Ollama..."
        Start-Process -FilePath $ollama.Source -ArgumentList "serve" -WindowStyle Hidden
        for ($i = 0; $i -lt 30; $i++) {
            Start-Sleep -Seconds 1
            if (Test-Ollama) { break }
        }
    }
}
if (Test-Ollama) {
    Write-Host "Ollama est actif (http://localhost:11434)."
} else {
    Write-Host "ATTENTION : Ollama n'est pas actif. Les reponses FAQ/simulation fonctionnent,"
    Write-Host "            mais les questions documentaires auront besoin d'Ollama."
    Write-Host "            Installez-le depuis https://ollama.com puis lancez : ollama pull llama3.2"
}

# 2. Serveur FastAPI ----------------------------------------------------------
Write-Host ""
Write-Host "Ouvrez votre navigateur sur : http://127.0.0.1:8000/avatar"
Write-Host "Documentation API           : http://127.0.0.1:8000/docs"
Write-Host "Pour arreter le serveur     : Ctrl+C"
Write-Host ""
python -m uvicorn backend.avatar_app:app --host 127.0.0.1 --port 8000
