"""Tier 2 AWS S3 sync: versioned Model Registry + PostgreSQL backups.

Layout in the bucket (Overview v3, Sections 3.3 / 3.4 #5)::

    s3://<S3_BUCKET_NAME>/models/<version>/<TICKER>/{xgboost_model.joblib, lstm_model.onnx,
                                                    feature_scaler.joblib, metadata.json}
    s3://<S3_BUCKET_NAME>/models/<version>/evaluation_summary.{csv,md}   # evaluation reports
    s3://<S3_BUCKET_NAME>/models/aiops/isolation_forest.joblib
    s3://<S3_BUCKET_NAME>/backups/<db>/<db>_<UTC timestamp>.dump         # pg_dump -Fc

Credentials
-----------
* Preferred (EC2): the instance IAM role. Leave ``AWS_ACCESS_KEY_ID`` /
  ``AWS_SECRET_ACCESS_KEY`` empty and boto3 resolves the role automatically.
* Workstation: static keys of a minimal IAM user in ``.env`` (never committed).

If ``S3_BUCKET_NAME`` is empty/placeholder, or no valid credentials can be resolved,
the tool logs a clear warning and exits with code 0 so Tier 1 (local) runs and the
Airflow DAG are never broken by a not-yet-configured cloud tier.

Usage
-----
    python -m src.cloud.s3_sync --upload                 # local models/ -> S3 (only changed files)
    python -m src.cloud.s3_sync --download --version v1  # S3 -> local models/ (atomic replace)
    python -m src.cloud.s3_sync --backup-db              # pg_dump -> s3://<bucket>/backups/
    python -m src.cloud.s3_sync --upload --dry-run       # show what would be transferred
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping

from dotenv import load_dotenv

try:  # boto3 is a production dependency, but the "not configured" path must not need it.
    import boto3
    from botocore.config import Config as BotoConfig
    from botocore.exceptions import BotoCoreError, ClientError
except ImportError:  # pragma: no cover - exercised only when boto3 is missing
    boto3 = None  # type: ignore[assignment]
    BotoConfig = None  # type: ignore[assignment]

    class BotoCoreError(Exception):  # type: ignore[no-redef]
        """Fallback so ``except`` clauses stay valid without botocore."""

    class ClientError(Exception):  # type: ignore[no-redef]
        """Fallback so ``except`` clauses stay valid without botocore."""


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("cloud.s3_sync")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_VERSION = "v1"
AIOPS_SUBDIR = "aiops"

EXIT_OK = 0
EXIT_ERROR = 1

_PLACEHOLDER_RE = re.compile(
    r"your|placeholder|changeme|change_me|replace|example|dummy|todo|xxx|<|>|\.\.\.",
    re.IGNORECASE,
)
# S3 bucket naming rules (lowercase, digits, dots, hyphens; 3-63 chars).
_BUCKET_RE = re.compile(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]")
_SKIP_SUFFIXES = (".part", ".tmp", ".pyc")
_SKIP_NAMES = {".gitkeep", ".DS_Store", "Thumbs.db"}


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class S3Config:
    bucket: str
    region: str
    access_key_id: str | None
    secret_access_key: str | None
    session_token: str | None
    models_prefix: str
    backups_prefix: str

    @property
    def uses_static_keys(self) -> bool:
        return bool(self.access_key_id and self.secret_access_key)


def is_placeholder(value: str | None) -> bool:
    """True for empty values or obvious template placeholders (``your_...``, ``<...>``, ...)."""
    value = (value or "").strip()
    return not value or bool(_PLACEHOLDER_RE.search(value))


def _valid_bucket(name: str) -> bool:
    return (
        not is_placeholder(name)
        and bool(_BUCKET_RE.fullmatch(name))
        and ".." not in name
        and not re.fullmatch(r"\d+\.\d+\.\d+\.\d+", name)
    )


def load_config(env: Mapping[str, str] | None = None) -> tuple[S3Config | None, list[str]]:
    """Resolve S3 settings from the environment.

    Returns ``(config, problems)``. ``config`` is ``None`` when the bucket is not usable.
    Placeholder static keys are dropped (``access_key_id=None``) so the boto3 default
    credential chain (EC2 IAM role) can still be used.
    """
    env = os.environ if env is None else env
    problems: list[str] = []

    bucket = (env.get("S3_BUCKET_NAME") or "").strip()
    region = (env.get("AWS_REGION") or env.get("AWS_DEFAULT_REGION") or "").strip()
    access_key = (env.get("AWS_ACCESS_KEY_ID") or "").strip()
    secret_key = (env.get("AWS_SECRET_ACCESS_KEY") or "").strip()
    session_token = (env.get("AWS_SESSION_TOKEN") or "").strip() or None

    if not _valid_bucket(bucket):
        problems.append("S3_BUCKET_NAME is empty, a placeholder, or not a valid bucket name")
    if is_placeholder(region):
        region = "us-east-1"
        problems.append("AWS_REGION is empty/placeholder; defaulting to us-east-1")

    keys_valid = bool(
        access_key
        and secret_key
        and not is_placeholder(access_key)
        and not is_placeholder(secret_key)
    )
    if not keys_valid:
        if access_key or secret_key:
            problems.append(
                "AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY are incomplete or placeholders; "
                "ignoring static keys"
            )
        access_key = secret_key = ""
        session_token = None

    if not _valid_bucket(bucket):
        return None, problems

    return (
        S3Config(
            bucket=bucket,
            region=region,
            access_key_id=access_key or None,
            secret_access_key=secret_key or None,
            session_token=session_token,
            models_prefix=(env.get("S3_MODELS_PREFIX") or "models").strip("/ ") or "models",
            backups_prefix=(env.get("S3_BACKUP_PREFIX") or "backups").strip("/ ") or "backups",
        ),
        problems,
    )


def _scrub_placeholder_env() -> None:
    """Remove placeholder static keys from this process so boto3 falls back to the IAM role."""
    for var in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        if var in os.environ and is_placeholder(os.environ[var]):
            os.environ.pop(var, None)
    access, secret = os.environ.get("AWS_ACCESS_KEY_ID"), os.environ.get("AWS_SECRET_ACCESS_KEY")
    if bool(access) != bool(secret):
        os.environ.pop("AWS_ACCESS_KEY_ID", None)
        os.environ.pop("AWS_SECRET_ACCESS_KEY", None)
        os.environ.pop("AWS_SESSION_TOKEN", None)


def build_s3_client(cfg: S3Config) -> Any | None:
    """Create an S3 client, or return ``None`` if no credentials can be resolved."""
    if boto3 is None:
        logger.warning("boto3 is not installed (pip install -r requirements-etl.txt); skipping.")
        return None

    if cfg.uses_static_keys:
        session = boto3.session.Session(
            aws_access_key_id=cfg.access_key_id,
            aws_secret_access_key=cfg.secret_access_key,
            aws_session_token=cfg.session_token,
            region_name=cfg.region,
        )
        source = "static keys from environment"
    else:
        _scrub_placeholder_env()
        session = boto3.session.Session(region_name=cfg.region)
        source = "default credential chain (EC2 IAM role / AWS profile)"

    if session.get_credentials() is None:
        return None
    logger.info("Using AWS credentials from %s (region=%s).", source, cfg.region)
    retry_cfg = BotoConfig(retries={"max_attempts": 5, "mode": "standard"}) if BotoConfig else None
    return session.client("s3", config=retry_cfg)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SyncTarget:
    local_dir: Path
    s3_prefix: str


@dataclass
class SyncStats:
    transferred: int = 0
    skipped: int = 0
    bytes_transferred: int = 0

    def __iadd__(self, other: "SyncStats") -> "SyncStats":
        self.transferred += other.transferred
        self.skipped += other.skipped
        self.bytes_transferred += other.bytes_transferred
        return self


def build_targets(models_dir: Path, version: str, models_prefix: str) -> list[SyncTarget]:
    """Versioned forecasting artifacts (+ evaluation reports) and the AIOps model."""
    return [
        SyncTarget(models_dir / version, f"{models_prefix}/{version}"),
        SyncTarget(models_dir / AIOPS_SUBDIR, f"{models_prefix}/{AIOPS_SUBDIR}"),
    ]


def file_md5(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.md5()  # noqa: S324 - integrity/ETag comparison, not security
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iter_local_files(root: Path) -> Iterator[Path]:
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name not in _SKIP_NAMES and not path.name.endswith(_SKIP_SUFFIXES):
            yield path


def _error_code(exc: ClientError) -> str:
    return str(getattr(exc, "response", {}).get("Error", {}).get("Code", ""))


def remote_md5(client: Any, bucket: str, key: str) -> str | None:
    """MD5 of an existing object (custom metadata first, then single-part ETag); None if absent."""
    try:
        head = client.head_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        if _error_code(exc) in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise
    meta_md5 = (head.get("Metadata") or {}).get("md5")
    if meta_md5:
        return meta_md5
    etag = str(head.get("ETag", "")).strip('"')
    return etag if "-" not in etag else None


def _safe_destination(local_dir: Path, relative_key: str) -> Path | None:
    """Resolve an S3 relative key under local_dir, rejecting path traversal."""
    if not relative_key or relative_key.startswith(("/", "\\")):
        return None
    root = local_dir.resolve()
    dest = (root / relative_key).resolve()
    try:
        dest.relative_to(root)
    except ValueError:
        return None
    return dest


# --------------------------------------------------------------------------- #
# Upload / download
# --------------------------------------------------------------------------- #
def upload_target(client: Any, bucket: str, target: SyncTarget, dry_run: bool = False) -> SyncStats:
    stats = SyncStats()
    if not target.local_dir.is_dir():
        logger.warning("Local directory %s does not exist; nothing to upload.", target.local_dir)
        return stats

    for path in iter_local_files(target.local_dir):
        rel = path.relative_to(target.local_dir).as_posix()
        key = f"{target.s3_prefix}/{rel}"
        md5 = file_md5(path)
        if remote_md5(client, bucket, key) == md5:
            stats.skipped += 1
            continue
        size = path.stat().st_size
        if dry_run:
            logger.info("[dry-run] would upload %s -> s3://%s/%s (%d B)", rel, bucket, key, size)
        else:
            client.upload_file(
                str(path),
                bucket,
                key,
                ExtraArgs={"Metadata": {"md5": md5}, "ServerSideEncryption": "AES256"},
            )
            logger.info("Uploaded %s -> s3://%s/%s (%d B)", rel, bucket, key, size)
        stats.transferred += 1
        stats.bytes_transferred += size
    return stats


def download_target(
    client: Any, bucket: str, target: SyncTarget, dry_run: bool = False
) -> SyncStats:
    stats = SyncStats()
    prefix = f"{target.s3_prefix}/"
    paginator = client.get_paginator("list_objects_v2")

    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []) or []:
            key: str = obj["Key"]
            if key.endswith("/"):
                continue
            dest = _safe_destination(target.local_dir, key[len(prefix):])
            if dest is None:
                logger.warning("Skipping unsafe S3 key outside %s: %s", prefix, key)
                continue
            etag = str(obj.get("ETag", "")).strip('"')
            if dest.exists() and etag and file_md5(dest) == etag:
                stats.skipped += 1
                continue
            size = int(obj.get("Size", 0))
            if dry_run:
                logger.info("[dry-run] would download s3://%s/%s -> %s", bucket, key, dest)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_name(dest.name + ".part")
                client.download_file(bucket, key, str(tmp))
                os.replace(tmp, dest)  # atomic swap: running inference never sees a half file
                logger.info("Downloaded s3://%s/%s -> %s (%d B)", bucket, key, dest, size)
            stats.transferred += 1
            stats.bytes_transferred += size
    if stats.transferred == 0 and stats.skipped == 0:
        logger.warning("No objects found under s3://%s/%s", bucket, prefix)
    return stats


def sync(
    client: Any,
    cfg: S3Config,
    direction: str,
    models_dir: Path,
    version: str,
    dry_run: bool = False,
) -> SyncStats:
    total = SyncStats()
    for target in build_targets(models_dir, version, cfg.models_prefix):
        if direction == "upload":
            total += upload_target(client, cfg.bucket, target, dry_run=dry_run)
        else:
            total += download_target(client, cfg.bucket, target, dry_run=dry_run)
    return total


# --------------------------------------------------------------------------- #
# PostgreSQL backup
# --------------------------------------------------------------------------- #
def backup_database(
    client: Any, cfg: S3Config, dry_run: bool = False, env: Mapping[str, str] | None = None
) -> int:
    """``pg_dump -Fc`` the application database and upload it to ``backups/``."""
    env = os.environ if env is None else env
    pg_dump = shutil.which("pg_dump")
    if pg_dump is None:
        logger.error("pg_dump not found on PATH; install postgresql-client to enable backups.")
        return EXIT_ERROR

    use_rds = bool((env.get("DB_HOST") or "").strip())
    host = (env.get("DB_HOST") if use_rds else env.get("POSTGRES_HOST")) or "localhost"
    port = (env.get("DB_PORT") if use_rds else env.get("POSTGRES_PORT")) or "5432"
    db = (env.get("DB_NAME") if use_rds else env.get("POSTGRES_DB")) or "stock_mlops"
    user = (env.get("DB_USER") if use_rds else env.get("POSTGRES_USER")) or "postgres"
    password = (
        (env.get("DB_PASSWORD") or env.get("POSTGRES_PASSWORD") or "")
        if use_rds
        else (env.get("POSTGRES_PASSWORD") or "")
    )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    key = f"{cfg.backups_prefix}/{db}/{db}_{stamp}.dump"

    if dry_run:
        logger.info("[dry-run] would pg_dump %s@%s:%s/%s -> s3://%s/%s",
                    user, host, port, db, cfg.bucket, key)
        return EXIT_OK

    with tempfile.TemporaryDirectory(prefix="pgdump_") as tmp_dir:
        dump_path = Path(tmp_dir) / f"{db}_{stamp}.dump"
        cmd = [pg_dump, "-h", host, "-p", str(port), "-U", user, "-d", db,
               "-Fc", "--no-owner", "--no-privileges", "-f", str(dump_path)]
        child_env = {**os.environ, "PGPASSWORD": password}
        child_env.setdefault("PGSSLMODE", env.get("PGSSLMODE", "prefer"))
        result = subprocess.run(cmd, env=child_env, capture_output=True, text=True, timeout=1800)
        if result.returncode != 0:
            logger.error("pg_dump failed (exit %d): %s", result.returncode, result.stderr.strip())
            return EXIT_ERROR
        size = dump_path.stat().st_size
        client.upload_file(
            str(dump_path), cfg.bucket, key, ExtraArgs={"ServerSideEncryption": "AES256"}
        )
    logger.info("Database backup uploaded -> s3://%s/%s (%.2f MB)", cfg.bucket, key, size / 1e6)
    return EXIT_OK


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sync model artifacts / evaluation reports / DB backups with AWS S3"
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--upload", action="store_true",
                        help="Upload local models/<version>/ and models/aiops/ to S3")
    action.add_argument("--download", action="store_true",
                        help="Download models/<version>/ and models/aiops/ from S3")
    action.add_argument("--backup-db", action="store_true",
                        help="pg_dump the PostgreSQL database and upload it to backups/")
    parser.add_argument("--version", default=os.getenv("MODEL_VERSION", DEFAULT_MODEL_VERSION),
                        help="Model artifact version (default: $MODEL_VERSION or v1)")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR,
                        help="Local models root directory (default: ./models)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Log planned transfers without changing anything")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(argv)

    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.version) or args.version in {".", ".."}:
        logger.error("Invalid --version %r.", args.version)
        return EXIT_ERROR

    cfg, problems = load_config()
    for problem in problems:
        logger.warning("%s.", problem)
    if cfg is None:
        logger.warning(
            "AWS S3 is not configured (set S3_BUCKET_NAME and AWS_REGION in .env). "
            "Skipping S3 sync - Tier 1 local ./models/ volume remains the source of truth."
        )
        return EXIT_OK

    try:
        client = build_s3_client(cfg)
        if client is None:
            logger.warning(
                "No valid AWS credentials found (AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY are "
                "empty or placeholders and no EC2 IAM role/profile is available). Skipping S3 sync."
            )
            return EXIT_OK

        if args.backup_db:
            return backup_database(client, cfg, dry_run=args.dry_run)

        direction = "upload" if args.upload else "download"
        stats = sync(client, cfg, direction, args.models_dir, args.version, dry_run=args.dry_run)
        logger.info(
            "S3 %s%s complete (bucket=%s, version=%s): %d transferred (%.2f MB), %d unchanged.",
            direction,
            " [dry-run]" if args.dry_run else "",
            cfg.bucket,
            args.version,
            stats.transferred,
            stats.bytes_transferred / 1e6,
            stats.skipped,
        )
        return EXIT_OK
    except (ClientError, BotoCoreError) as exc:
        code = _error_code(exc) if isinstance(exc, ClientError) else type(exc).__name__
        logger.error("S3 operation failed (%s): %s", code, exc)
        return EXIT_ERROR
    except (OSError, subprocess.SubprocessError) as exc:
        logger.error("S3 sync failed: %s: %s", type(exc).__name__, exc)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
