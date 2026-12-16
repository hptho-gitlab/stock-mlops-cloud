#!/usr/bin/env bash
# ==============================================================================
# AWS EC2 Bootstrap Script (Ubuntu 22.04 LTS Jammy / Ubuntu 24.04 LTS Noble)
# Project: Stock MLOps & AIOps Cloud Platform
#
# Actions (idempotent):
#   1. Provision & persist a 2 GB /swapfile (prevents OOM on t3.small / Free Tier)
#   2. Install Git, PostgreSQL client (pg_dump/psql), and TLS prerequisites
#   3. Install official Docker Engine + Docker Compose v2 plugin
#   4. Enable Docker daemon and grant the EC2 user non-root docker permissions
#
# Usage on EC2:
#   chmod +x scripts/setup_ec2.sh
#   sudo ./scripts/setup_ec2.sh
# ==============================================================================

set -euo pipefail

SWAP_FILE="${SWAP_FILE:-/swapfile}"
SWAP_SIZE_MB="${SWAP_SIZE_MB:-2048}"
TARGET_USER="${SUDO_USER:-ubuntu}"

if [[ "${EUID}" -ne 0 ]]; then
    echo "[ERROR] Please run this script with sudo: sudo ./scripts/setup_ec2.sh" >&2
    exit 1
fi

export DEBIAN_FRONTEND=noninteractive

echo "============================================================"
echo "[1/4] Configuring ${SWAP_SIZE_MB} MB swap file (${SWAP_FILE})"
echo "============================================================"
if swapon --show=NAME --noheadings | grep -Fxq "${SWAP_FILE}"; then
    echo "[OK] Swap file ${SWAP_FILE} is already active."
else
    if [[ ! -f "${SWAP_FILE}" ]]; then
        if ! fallocate -l "${SWAP_SIZE_MB}M" "${SWAP_FILE}" 2>/dev/null; then
            dd if=/dev/zero of="${SWAP_FILE}" bs=1M count="${SWAP_SIZE_MB}" status=progress
        fi
    fi
    chmod 600 "${SWAP_FILE}"
    mkswap "${SWAP_FILE}"
    swapon "${SWAP_FILE}"
    echo "[OK] Activated ${SWAP_SIZE_MB} MB swap at ${SWAP_FILE}."
fi

if ! grep -Fq "${SWAP_FILE} " /etc/fstab; then
    echo "${SWAP_FILE} none swap sw 0 0" >> /etc/fstab
    echo "[OK] Persisted ${SWAP_FILE} in /etc/fstab."
fi

cat >/etc/sysctl.d/99-stock-mlops-swap.conf <<'EOF'
vm.swappiness=10
vm.vfs_cache_pressure=50
EOF
sysctl --system >/dev/null

echo "============================================================"
echo "[2/4] Installing Git, PostgreSQL client & system dependencies"
echo "============================================================"
apt-get update -y
apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    git \
    gnupg \
    lsb-release \
    postgresql-client

echo "============================================================"
echo "[3/4] Installing Docker Engine & Docker Compose v2 plugin"
echo "============================================================"
if command -v docker >/dev/null 2>&1 && docker compose version >/dev/null 2>&1; then
    echo "[OK] Docker and Docker Compose plugin are already installed."
else
    install -m 0755 -d /etc/apt/keyrings
    curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
    chmod a+r /etc/apt/keyrings/docker.asc

    UBUNTU_CODENAME="$(. /etc/os-release && echo "${VERSION_CODENAME}")"
    ARCH="$(dpkg --print-architecture)"
    cat >/etc/apt/sources.list.d/docker.list <<EOF
deb [arch=${ARCH} signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${UBUNTU_CODENAME} stable
EOF

    apt-get update -y
    apt-get install -y --no-install-recommends \
        docker-ce \
        docker-ce-cli \
        containerd.io \
        docker-buildx-plugin \
        docker-compose-plugin
fi

systemctl enable --now docker

echo "============================================================"
echo "[4/4] Configuring user permissions & project directories"
echo "============================================================"
if id -u "${TARGET_USER}" >/dev/null 2>&1; then
    usermod -aG docker "${TARGET_USER}"
    echo "[OK] Added '${TARGET_USER}' to the 'docker' group (re-login or run 'newgrp docker')."
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [[ -f "${REPO_ROOT}/docker-compose.prod.yml" ]]; then
    mkdir -p "${REPO_ROOT}/models/v1" "${REPO_ROOT}/models/aiops"
    # Ensure Airflow container (uid=50000, gid=0) can write pulled S3 model artifacts
    chmod -R a+rwX "${REPO_ROOT}/models"
fi

echo ""
echo "============================================================"
echo "EC2 Bootstrap Complete!"
echo "------------------------------------------------------------"
free -h
echo "------------------------------------------------------------"
git --version
docker --version
docker compose version
echo "============================================================"
echo "Next steps:"
echo "  1. Log out and back in (or run: newgrp docker)"
echo "  2. cp .env.example .env && nano .env   # set RDS DB_* and S3_BUCKET_NAME"
echo "  3. psql -h <RDS_ENDPOINT> -U <DB_USER> -d <DB_NAME> -f sql/init.sql"
echo "  4. docker compose -f docker-compose.prod.yml up -d --build"
echo "============================================================"
