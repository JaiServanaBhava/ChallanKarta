"""Dual HTTP/HTTPS LAN + Cloudflare Tunnel Launcher for ChallanKarta."""

from __future__ import annotations

import ipaddress
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import uvicorn
from backend.database import DATA_DIR
from backend.main import get_lan_ip


def ensure_lan_tls_cert(lan_ip: str) -> tuple[Path, Path] | None:
    """Generate a self-signed SAN TLS certificate covering the current 192.168.x.x LAN IP."""
    cert_dir = DATA_DIR / "certs"
    cert_dir.mkdir(parents=True, exist_ok=True)
    cert_path = cert_dir / "lan_cert.pem"
    key_path = cert_dir / "lan_key.pem"
    ip_marker = cert_dir / "lan_ip.txt"

    if cert_path.exists() and key_path.exists() and ip_marker.exists():
        if ip_marker.read_text(encoding="utf-8").strip() == lan_ip:
            return cert_path, key_path

    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID

        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        subject = issuer = x509.Name(
            [
                x509.NameAttribute(NameOID.COUNTRY_NAME, "IN"),
                x509.NameAttribute(NameOID.STATE_OR_PROVINCE_NAME, "Andhra Pradesh"),
                x509.NameAttribute(NameOID.ORGANIZATION_NAME, "ChallanKarta"),
                x509.NameAttribute(NameOID.COMMON_NAME, lan_ip),
            ]
        )
        san_list: list[x509.GeneralName] = [
            x509.DNSName("localhost"),
            x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
        ]
        try:
            san_list.append(x509.IPAddress(ipaddress.ip_address(lan_ip)))
        except ValueError:
            pass

        now = datetime.now(timezone.utc)
        cert = (
            x509.CertificateBuilder()
            .subject_name(subject)
            .issuer_name(issuer)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(minutes=5))
            .not_valid_after(now + timedelta(days=365))
            .add_extension(x509.SubjectAlternativeName(san_list), critical=False)
            .sign(key, hashes.SHA256())
        )

        key_path.write_bytes(
            key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.TraditionalOpenSSL,
                encryption_algorithm=serialization.NoEncryption(),
            )
        )
        cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
        ip_marker.write_text(lan_ip, encoding="utf-8")
        return cert_path, key_path
    except Exception as exc:
        print(f"[Warn] TLS cert generation skipped ({exc}); running HTTP only.")
        return None


def _find_cloudflared_binary() -> str | None:
    found = shutil.which("cloudflared")
    if found:
        return found
    for candidate in (
        APP_DIR / "bin" / "cloudflared",
        APP_DIR / "bin" / "cloudflared.exe",
        APP_DIR / "cloudflared.exe",
        Path("/opt/homebrew/bin/cloudflared"),
        Path("/usr/local/bin/cloudflared"),
        Path(r"C:\Program Files (x86)\cloudflared\cloudflared.exe"),
        Path(r"C:\Program Files\cloudflared\cloudflared.exe"),
    ):
        if candidate.exists():
            return str(candidate)
    return None


def start_cloudflare_tunnel_async(target_http_port: int) -> None:
    """Start Cloudflare Quick Tunnel if cloudflared is installed; record live URL for /api/server/info."""
    cf_file = DATA_DIR / "cloudflare_url.txt"
    cf_file.unlink(missing_ok=True)
    if os.getenv("CHALLANKARTA_CLOUDFLARE", "1") == "0":
        return
    binary = _find_cloudflared_binary()
    if not binary:
        print(
            f"  >>> Cloudflare Quick Tunnel   : Ready (install cloudflared & run: cloudflared tunnel --url http://127.0.0.1:{target_http_port})",
            flush=True,
        )
        return

    def _runner() -> None:
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/IM", "cloudflared.exe"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                subprocess.run(["pkill", "-f", "cloudflared tunnel"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            proc = subprocess.Popen(
                [binary, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{target_http_port}"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            url_re = re.compile(r"(https://[a-z0-9-]+\.trycloudflare\.com)", re.IGNORECASE)
            if proc.stdout:
                for line in proc.stdout:
                    m = url_re.search(line)
                    if m:
                        pub_url = m.group(1)
                        os.environ["CHALLANKARTA_PUBLIC_URL"] = pub_url
                        cf_file.write_text(pub_url, encoding="utf-8")
                        print(f"  >>> Cloudflare Public HTTPS   : {pub_url}", flush=True)
        except Exception as exc:
            print(f"[Warn] Cloudflare tunnel failed: {exc}", flush=True)

    threading.Thread(target=_runner, name="ck-cloudflare-tunnel", daemon=True).start()


def _is_port_busy(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _free_ports_before_start(ports: list[int]) -> None:
    """Reclaim ports 8000/8443 cleanly if an earlier ChallanKarta instance is still running (prevents WinError 10048)."""
    busy_ports = [p for p in ports if _is_port_busy(p)]
    if not busy_ports:
        return

    my_pid = os.getpid()
    pids_to_kill: set[int] = set()
    try:
        if os.name == "nt":
            out = subprocess.check_output(["netstat", "-ano"], text=True, stderr=subprocess.DEVNULL)
            for line in out.splitlines():
                parts = line.split()
                if len(parts) >= 5 and parts[3].upper() == "LISTENING":
                    addr = parts[1]
                    for p in busy_ports:
                        if addr.endswith(f":{p}"):
                            try:
                                pid = int(parts[4])
                                if pid > 0 and pid != my_pid:
                                    pids_to_kill.add(pid)
                            except ValueError:
                                pass
        else:
            for p in busy_ports:
                try:
                    out = subprocess.check_output(["lsof", "-ti", f"tcp:{p}"], text=True, stderr=subprocess.DEVNULL)
                    for tok in out.split():
                        pid = int(tok.strip())
                        if pid > 0 and pid != my_pid:
                            pids_to_kill.add(pid)
                except Exception:
                    pass
    except Exception:
        pass

    for pid in pids_to_kill:
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                os.kill(pid, signal.SIGTERM)
        except Exception:
            pass

    if pids_to_kill:
        print(f"  [Port Fix] Freed previous listener PID(s) {sorted(pids_to_kill)} on port(s) {busy_ports}", flush=True)
        for _ in range(15):
            if not any(_is_port_busy(p) for p in busy_ports):
                break
            time.sleep(0.25)


if __name__ == "__main__":
    http_port = int(os.getenv("PORT", "8000"))
    https_port = int(os.getenv("HTTPS_PORT", "8443"))
    _free_ports_before_start([http_port, https_port])
    os.environ.setdefault("CHALLANKARTA_FORCE_HTTPS", "1")
    os.environ.setdefault("CHALLANKARTA_SILENCE_BOOT_BANNER", "1")
    lan_ip = get_lan_ip()

    certs = ensure_lan_tls_cert(lan_ip)
    print("\n" + "=" * 68, flush=True)
    if certs:
        cert_file, key_file = certs
        print(f"  >>> ChallanKarta HTTPS (LAN)  : https://{lan_ip}:{https_port}", flush=True)
        print(f"  >>> HTTP Auto-Upgrade Redirect: http://{lan_ip}:{http_port} -> HTTPS", flush=True)
        print(f"  >>> Cloudflare Origin Target  : http://127.0.0.1:{http_port}", flush=True)
        start_cloudflare_tunnel_async(http_port)
        threading.Thread(
            target=uvicorn.run,
            kwargs={
                "app": "backend.main:app",
                "host": "0.0.0.0",
                "port": http_port,
                "reload": False,
                "log_level": "warning",
            },
            name="ck-http-redirect",
            daemon=True,
        ).start()
        print("=" * 68 + "\n", flush=True)
        uvicorn.run(
            "backend.main:app",
            host="0.0.0.0",
            port=https_port,
            ssl_certfile=str(cert_file),
            ssl_keyfile=str(key_file),
            reload=False,
        )
    else:
        print(f"  >>> ChallanKarta HTTP Fallback: http://{lan_ip}:{http_port}", flush=True)
        start_cloudflare_tunnel_async(http_port)
        print("=" * 68 + "\n", flush=True)
        uvicorn.run("backend.main:app", host="0.0.0.0", port=http_port, reload=False)
