# ChallanKarta — LAN & Portable Multi-System Deployment Guide

## 1. Run Locally for Everyone on Your Wi-Fi / Hotspot (`192.168.x.x`)
Double-click `start_lan.bat` or run in CMD:
```powershell
cd app
python run_lan.py
```
This automatically binds to `0.0.0.0:8000` and prints your machine's `http://192.168.x.x:8000` URL in the terminal.

## 2. Move the Server + Database to Another System / Main Server
The database and uploads folders are completely portable via environment variables:
- `CHALLANKARTA_DB_PATH` — path to SQLite DB (default `./data/challankarta.db`)
- `CHALLANKARTA_DATA_DIR` — data directory
- `CHALLANKARTA_UPLOADS_DIR` — uploaded images/videos/audio directory
- `CHALLANKARTA_MAIN_SERVER_URL` — optional remote server URL if deploying frontend/stateless nodes separately

To migrate to another machine: copy `app/` (or `app/data/challankarta.db` + `app/uploads/`) and run `python run_lan.py`.

## 3. Running Frontend / Stateless Node Without Local DB
Open the Burger Menu → **Developer** → **Backend Server URL** on any browser and enter your main server's `http://192.168.x.x:8000` address (leave blank to use the same host).
