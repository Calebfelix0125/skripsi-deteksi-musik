<#
Buka aplikasi Deteksi Musik AI ke internet lewat Cloudflare Quick Tunnel (gratis, tanpa akun).

Yang dibuka ke internet HANYA Streamlit (port 8501). API (8000) dan PostgreSQL (5432) tetap
hanya bisa diakses dari laptop ini -- Streamlit memanggil API dari sisi server.

Jalankan dari folder proyek:
    powershell -ExecutionPolicy Bypass -File deploy\jalankan_publik.ps1

Alamat publik (https://....trycloudflare.com) muncul di jendela ini dan BERUBAH setiap kali
script dijalankan. Ctrl+C = tutup akses publik; API & Streamlit tetap jalan di jendelanya sendiri.
Laptop harus tetap menyala (jangan sleep) selama aplikasi dipakai.
#>
$ErrorActionPreference = "Stop"
$akar = Split-Path $PSScriptRoot -Parent
Set-Location $akar

function Test-Port([int]$port) {
    [bool](Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue)
}

# PATH jendela PowerShell lama belum tentu memuat folder cloudflared -> cek juga lokasi pasang winget
$cloudflared = (Get-Command cloudflared -ErrorAction SilentlyContinue).Source
if (-not $cloudflared) {
    $cloudflared = @("${env:ProgramFiles(x86)}\cloudflared\cloudflared.exe", "$env:ProgramFiles\cloudflared\cloudflared.exe") |
        Where-Object { Test-Path $_ } | Select-Object -First 1
}
if (-not $cloudflared) {
    Write-Host "cloudflared belum terpasang. Pasang sekali saja, lalu buka PowerShell BARU dan jalankan script ini lagi:" -ForegroundColor Yellow
    Write-Host "    winget install --id Cloudflare.cloudflared"
    exit 1
}
if (-not (Test-Path ".env")) {
    Write-Host ".env tidak ditemukan di $akar" -ForegroundColor Red
    exit 1
}
if (-not (Test-Port 5432)) {
    Write-Host "PostgreSQL (port 5432) belum jalan. Nyalakan service PostgreSQL dulu." -ForegroundColor Red
    exit 1
}

if (Test-Port 8000) {
    Write-Host "API sudah jalan di port 8000 -> dipakai."
} else {
    Write-Host "Menyalakan API di jendela baru (memuat model ~30 detik) ..."
    Start-Process powershell -WorkingDirectory $akar -ArgumentList "-NoExit", "-Command",
        "python -m uvicorn api.main:app --host 127.0.0.1 --port 8000"
}
if (Test-Port 8501) {
    Write-Host "Streamlit sudah jalan di port 8501 -> dipakai."
} else {
    Write-Host "Menyalakan Streamlit di jendela baru ..."
    Start-Process powershell -WorkingDirectory $akar -ArgumentList "-NoExit", "-Command",
        "python -m streamlit run web/app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true"
}

# Akses publik baru dibuka setelah API selesai memuat model.
$batas = (Get-Date).AddSeconds(180)
while ($true) {
    try {
        $m = Invoke-RestMethod "http://127.0.0.1:8000/api/v1/models" -TimeoutSec 5
        break
    } catch {
        if ((Get-Date) -gt $batas) {
            Write-Host "API belum siap setelah 3 menit -- cek pesan error di jendela API." -ForegroundColor Red
            exit 1
        }
        Start-Sleep -Seconds 3
    }
}
Write-Host ("Model aktif: XGBoost = {0}, ResNet-18 = {1}" -f $m.versions.xgboost, $m.versions.resnet18) -ForegroundColor Green

Write-Host ""
Write-Host "Membuka akses publik. Bagikan alamat 'https://....trycloudflare.com' yang muncul di bawah." -ForegroundColor Cyan
Write-Host "Ctrl+C = tutup akses publik." -ForegroundColor Cyan
& $cloudflared tunnel --url http://127.0.0.1:8501
