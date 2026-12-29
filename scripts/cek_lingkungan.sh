#!/usr/bin/env bash
# Jalankan dari Ubuntu. Skrip ini hanya memeriksa lingkungan proyek.
set -eu
cd "$(dirname "$0")/.."
source .venv/bin/activate
head -1 /etc/os-release
uname -r
nproc
free -h
ip route show default
for host in github.com pypi.org; do
    getent hosts "$host" >/dev/null
    curl -IsS --max-time 15 "https://$host" -o /dev/null -w "$host HTTP %{http_code}\n"
done
command -v python
python -m pip --version
python hello.py
git status --short
command -v code

