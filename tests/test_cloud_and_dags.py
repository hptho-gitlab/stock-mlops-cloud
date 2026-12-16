"""Unit tests for Stage 5: AWS S3 sync CLI, Apache Airflow DAGs, and production configs."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import sys
import types
from contextvars import ContextVar
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError

from src.cloud import s3_sync
from src.db import get_database_url

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DAGS_DIR = PROJECT_ROOT / "airflow" / "dags"


# --------------------------------------------------------------------------- #
# Lightweight Airflow shim for Windows / Python 3.14 test environments
# (Uses real apache-airflow automatically whenever installed, e.g., Linux CI)
# --------------------------------------------------------------------------- #
def _install_airflow_shim_if_needed() -> None:
    try:
        from airflow import DAG as _real_dag  # noqa: F401
        from airflow.operators.bash import BashOperator as _real_bash  # noqa: F401

        return
    except ImportError:
        pass

    active_dag: ContextVar[Any] = ContextVar("active_dag", default=None)

    class _StubDAG:
        def __init__(self, dag_id: str, **kwargs: Any) -> None:
            self.dag_id = dag_id
            self.description = kwargs.get("description", "")
            self.default_args = dict(kwargs.get("default_args") or {})
            self.schedule = kwargs.get("schedule", kwargs.get("schedule_interval"))
            self.schedule_interval = self.schedule
            self.start_date = kwargs.get("start_date")
            self.catchup = kwargs.get("catchup", False)
            self.max_active_runs = kwargs.get("max_active_runs", 16)
            self.tags = list(kwargs.get("tags") or [])
            self.task_dict: dict[str, _StubBaseOperator] = {}
            self._token: Any = None

        @property
        def tasks(self) -> list["_StubBaseOperator"]:
            return list(self.task_dict.values())

        def add_task(self, task: "_StubBaseOperator") -> None:
            if task.task_id in self.task_dict:
                raise ValueError(f"Duplicate task_id {task.task_id!r} in DAG {self.dag_id!r}")
            self.task_dict[task.task_id] = task

        def __enter__(self) -> "_StubDAG":
            self._token = active_dag.set(self)
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            active_dag.reset(self._token)

    class _StubBaseOperator:
        def __init__(self, task_id: str, dag: _StubDAG | None = None, **kwargs: Any) -> None:
            self.task_id = task_id
            self.kwargs = kwargs
            self.upstream_task_ids: set[str] = set()
            self.downstream_task_ids: set[str] = set()
            target_dag = dag or active_dag.get()
            self.dag = target_dag
            if target_dag is not None:
                target_dag.add_task(self)

        def set_downstream(self, other: "_StubBaseOperator") -> "_StubBaseOperator":
            self.downstream_task_ids.add(other.task_id)
            other.upstream_task_ids.add(self.task_id)
            return other

        def __rshift__(self, other: "_StubBaseOperator") -> "_StubBaseOperator":
            return self.set_downstream(other)

    class _StubBashOperator(_StubBaseOperator):
        def __init__(
            self,
            task_id: str,
            bash_command: str,
            cwd: str | None = None,
            env: dict[str, str] | None = None,
            **kwargs: Any,
        ) -> None:
            super().__init__(task_id=task_id, **kwargs)
            self.bash_command = bash_command
            self.cwd = cwd
            self.env = env

    airflow_mod = types.ModuleType("airflow")
    airflow_mod.DAG = _StubDAG  # type: ignore[attr-defined]
    operators_mod = types.ModuleType("airflow.operators")
    bash_mod = types.ModuleType("airflow.operators.bash")
    bash_mod.BashOperator = _StubBashOperator  # type: ignore[attr-defined]

    sys.modules["airflow"] = airflow_mod
    sys.modules["airflow.operators"] = operators_mod
    sys.modules["airflow.operators.bash"] = bash_mod


def _load_dag_module(filename: str) -> types.ModuleType:
    _install_airflow_shim_if_needed()
    path = DAGS_DIR / filename
    assert path.is_file(), f"Missing DAG file: {path}"
    spec = importlib.util.spec_from_file_location(f"_test_dag_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _dag_schedule(dag: Any) -> str | None:
    sched = getattr(dag, "schedule", None)
    if sched is None:
        sched = getattr(dag, "schedule_interval", None)
    return str(sched) if sched is not None else None


# --------------------------------------------------------------------------- #
# 1. Apache Airflow DAG syntax, schedules, and task dependencies
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "dag_file",
    ["stock_daily_pipeline.py", "aiops_health_monitor.py"],
)
def test_dag_files_valid_ast_and_no_prohibited_imports(dag_file: str) -> None:
    source = (DAGS_DIR / dag_file).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=dag_file)

    prohibited = {"torch", "tensorflow", "openai", "anthropic", "google"}
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])

    assert imported_roots.isdisjoint(prohibited)


def test_stock_daily_pipeline_dag_schedule_and_sequential_chain() -> None:
    mod = _load_dag_module("stock_daily_pipeline.py")
    dag = mod.dag

    assert dag.dag_id == "stock_daily_pipeline"
    assert _dag_schedule(dag) == "0 22 * * 1-5"
    assert dag.catchup is False
    assert dag.max_active_runs == 1
    assert dag.default_args["retries"] >= 1

    assert set(dag.task_dict.keys()) == {
        "etl_pipeline",
        "batch_inference",
        "s3_artifact_sync",
    }

    t_etl = dag.task_dict["etl_pipeline"]
    t_inf = dag.task_dict["batch_inference"]
    t_s3 = dag.task_dict["s3_artifact_sync"]

    # Commands must invoke the three production modules in order
    assert "python -m src.etl.pipeline" in t_etl.bash_command
    assert "python -m src.inference.predict" in t_inf.bash_command
    assert "python -m src.cloud.s3_sync --upload" in t_s3.bash_command

    # Strict linear chain: etl_pipeline -> batch_inference -> s3_artifact_sync
    assert t_etl.upstream_task_ids == set()
    assert t_etl.downstream_task_ids == {"batch_inference"}
    assert t_inf.upstream_task_ids == {"etl_pipeline"}
    assert t_inf.downstream_task_ids == {"s3_artifact_sync"}
    assert t_s3.upstream_task_ids == {"batch_inference"}
    assert t_s3.downstream_task_ids == set()


def test_aiops_health_monitor_dag_schedule_and_command() -> None:
    mod = _load_dag_module("aiops_health_monitor.py")
    dag = mod.dag

    assert dag.dag_id == "aiops_health_monitor"
    assert _dag_schedule(dag) == "*/5 * * * *"
    assert dag.catchup is False
    assert dag.max_active_runs == 1

    assert list(dag.task_dict.keys()) == ["aiops_telemetry_check"]
    t_mon = dag.task_dict["aiops_telemetry_check"]
    assert "python -m src.aiops.monitor" in t_mon.bash_command
    assert t_mon.upstream_task_ids == set()
    assert t_mon.downstream_task_ids == set()


# --------------------------------------------------------------------------- #
# 2. AWS S3 Sync CLI — placeholder / missing credentials graceful exit (code 0)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "bucket,access_key,secret_key",
    [
        ("", "", ""),
        ("your-s3-bucket-name", "your_aws_access_key_id", "your_aws_secret_access_key"),
        ("<S3_BUCKET_NAME>", "AKIAIOSFODNN7EXAMPLE", "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"),
        ("placeholder-bucket", "changeme", "changeme"),
    ],
)
def test_s3_sync_exits_zero_with_warning_on_empty_or_placeholder_bucket(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
    bucket: str,
    access_key: str,
    secret_key: str,
) -> None:
    monkeypatch.setattr(s3_sync, "load_dotenv", lambda: None)
    monkeypatch.setenv("S3_BUCKET_NAME", bucket)
    monkeypatch.setenv("AWS_REGION", "ap-southeast-1")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", access_key)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", secret_key)

    with patch.object(s3_sync, "build_s3_client") as mock_builder:
        rc = s3_sync.main(["--upload", "--models-dir", str(tmp_path)])

    assert rc == 0
    mock_builder.assert_not_called()
    assert "Skipping S3 sync" in caplog.text


def test_s3_sync_exits_zero_when_bucket_set_but_no_credentials_exist(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(s3_sync, "load_dotenv", lambda: None)
    monkeypatch.setenv("S3_BUCKET_NAME", "stock-mlops-prod-registry")
    monkeypatch.setenv("AWS_REGION", "ap-southeast-1")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "your_key_here")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "your_secret_here")

    mock_session = MagicMock()
    mock_session.get_credentials.return_value = None

    with patch.object(s3_sync.boto3.session, "Session", return_value=mock_session):
        rc = s3_sync.main(["--download", "--models-dir", str(tmp_path)])

    assert rc == 0
    assert "No valid AWS credentials found" in caplog.text


# --------------------------------------------------------------------------- #
# 3. AWS S3 Sync CLI — mocked boto3 upload, download, dedup, and backup
# --------------------------------------------------------------------------- #
def _seed_local_models(models_root: Path) -> dict[str, bytes]:
    """Create synthetic models/v1/, evaluation reports, and models/aiops/ files."""
    files = {
        "v1/AAPL/xgboost_model.joblib": b"xgb-binary-payload",
        "v1/AAPL/lstm_model.onnx": b"onnx-binary-payload",
        "v1/AAPL/feature_scaler.joblib": b"scaler-binary-payload",
        "v1/AAPL/metadata.json": b'{"model_version": "v1", "ticker": "AAPL"}',
        "v1/evaluation_summary.csv": b"ticker,model,rmse\nAAPL,xgboost,5.09\n",
        "v1/evaluation_summary.md": b"# Evaluation Summary\n",
        "aiops/isolation_forest.joblib": b"iforest-binary-payload",
    }
    for rel, content in files.items():
        path = models_root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    # Ignored housekeeping / temp files must never be uploaded
    (models_root / "v1" / ".gitkeep").write_bytes(b"")
    (models_root / "v1" / "stale.onnx.part").write_bytes(b"partial")
    return files


def _not_found_client_error() -> ClientError:
    return ClientError(
        {"Error": {"Code": "404", "Message": "Not Found"}},
        "HeadObject",
    )


def test_s3_upload_transfers_artifacts_and_skips_unchanged_on_rerun(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    files = _seed_local_models(tmp_path)

    monkeypatch.setattr(s3_sync, "load_dotenv", lambda: None)
    monkeypatch.setenv("S3_BUCKET_NAME", "stock-mlops-registry-test")
    monkeypatch.setenv("AWS_REGION", "ap-southeast-1")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIATEST1234567890AB")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "superSecretTestKeyValue0123456789ABCDEFGH")

    remote_store: dict[str, dict[str, Any]] = {}
    mock_client = MagicMock()

    def fake_head_object(Bucket: str, Key: str) -> dict[str, Any]:
        if Key not in remote_store:
            raise _not_found_client_error()
        md5 = remote_store[Key]["md5"]
        return {"ETag": f'"{md5}"', "Metadata": {"md5": md5}}

    def fake_upload_file(
        Filename: str, Bucket: str, Key: str, ExtraArgs: dict[str, Any]
    ) -> None:
        data = Path(Filename).read_bytes()
        assert Bucket == "stock-mlops-registry-test"
        assert ExtraArgs["ServerSideEncryption"] == "AES256"
        remote_store[Key] = {"data": data, "md5": ExtraArgs["Metadata"]["md5"]}

    mock_client.head_object.side_effect = fake_head_object
    mock_client.upload_file.side_effect = fake_upload_file

    mock_session = MagicMock()
    mock_session.get_credentials.return_value = MagicMock()
    mock_session.client.return_value = mock_client

    with patch.object(s3_sync.boto3.session, "Session", return_value=mock_session):
        rc1 = s3_sync.main(["--upload", "--version", "v1", "--models-dir", str(tmp_path)])
        assert rc1 == 0
        assert mock_client.upload_file.call_count == len(files)

        expected_keys = {f"models/{rel}" for rel in files}
        assert set(remote_store.keys()) == expected_keys

        # Second run with identical local files must skip all objects via MD5 match
        rc2 = s3_sync.main(["--upload", "--version", "v1", "--models-dir", str(tmp_path)])
        assert rc2 == 0
        assert mock_client.upload_file.call_count == len(files)


def test_s3_download_restores_artifacts_atomically_and_blocks_traversal(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(s3_sync, "load_dotenv", lambda: None)
    monkeypatch.setenv("S3_BUCKET_NAME", "stock-mlops-registry-test")
    monkeypatch.setenv("AWS_REGION", "ap-southeast-1")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIATEST1234567890AB")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "superSecretTestKeyValue0123456789ABCDEFGH")

    s3_objects = {
        "models/v1/AAPL/lstm_model.onnx": b"onnx-from-s3",
        "models/v1/evaluation_summary.md": b"# Summary from S3\n",
        "models/aiops/isolation_forest.joblib": b"iforest-from-s3",
        # Malicious traversal key that must be rejected
        "models/v1/../../escaped.txt": b"evil",
    }

    mock_client = MagicMock()
    paginator = MagicMock()

    def fake_paginate(Bucket: str, Prefix: str) -> list[dict[str, Any]]:
        contents = [
            {
                "Key": k,
                "Size": len(v),
                "ETag": f'"{hashlib.md5(v).hexdigest()}"',
            }
            for k, v in s3_objects.items()
            if k.startswith(Prefix)
        ]
        return [{"Contents": contents}]

    def fake_download_file(Bucket: str, Key: str, Filename: str) -> None:
        Path(Filename).write_bytes(s3_objects[Key])

    paginator.paginate.side_effect = fake_paginate
    mock_client.get_paginator.return_value = paginator
    mock_client.download_file.side_effect = fake_download_file

    mock_session = MagicMock()
    mock_session.get_credentials.return_value = MagicMock()
    mock_session.client.return_value = mock_client

    dest_dir = tmp_path / "downloaded_models"
    with patch.object(s3_sync.boto3.session, "Session", return_value=mock_session):
        rc = s3_sync.main(["--download", "--version", "v1", "--models-dir", str(dest_dir)])

    assert rc == 0
    assert (dest_dir / "v1" / "AAPL" / "lstm_model.onnx").read_bytes() == b"onnx-from-s3"
    assert (dest_dir / "v1" / "evaluation_summary.md").read_bytes() == b"# Summary from S3\n"
    assert (dest_dir / "aiops" / "isolation_forest.joblib").read_bytes() == b"iforest-from-s3"
    assert not (tmp_path / "escaped.txt").exists()
    assert list(dest_dir.rglob("*.part")) == []


def test_s3_database_backup_uses_rds_env_and_uploads_encrypted_dump(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = s3_sync.S3Config(
        bucket="stock-mlops-registry-test",
        region="ap-southeast-1",
        access_key_id="AKIATEST",
        secret_access_key="SECRETTEST",
        session_token=None,
        models_prefix="models",
        backups_prefix="backups",
    )
    env = {
        "DB_HOST": "stock-rds.abc123.ap-southeast-1.rds.amazonaws.com",
        "DB_PORT": "5432",
        "DB_NAME": "stock_mlops",
        "DB_USER": "postgres_admin",
        "DB_PASSWORD": "rds_secret_password",
    }

    mock_client = MagicMock()

    def fake_run(cmd: list[str], **kwargs: Any) -> MagicMock:
        out_idx = cmd.index("-f") + 1
        Path(cmd[out_idx]).write_bytes(b"PGDMP-binary-backup")
        assert "stock-rds.abc123.ap-southeast-1.rds.amazonaws.com" in cmd
        assert kwargs["env"]["PGPASSWORD"] == "rds_secret_password"
        return MagicMock(returncode=0, stderr="")

    monkeypatch.setattr(s3_sync.shutil, "which", lambda _: "/usr/bin/pg_dump")
    monkeypatch.setattr(s3_sync.subprocess, "run", fake_run)

    rc = s3_sync.backup_database(mock_client, cfg, dry_run=False, env=env)
    assert rc == 0
    mock_client.upload_file.assert_called_once()
    _, bucket_arg, key_arg = mock_client.upload_file.call_args.args
    extra_args = mock_client.upload_file.call_args.kwargs["ExtraArgs"]
    assert bucket_arg == "stock-mlops-registry-test"
    assert key_arg.startswith("backups/stock_mlops/stock_mlops_") and key_arg.endswith(".dump")
    assert extra_args["ServerSideEncryption"] == "AES256"


# --------------------------------------------------------------------------- #
# 4. RDS DB_* environment mapping & production deployment artifacts check
# --------------------------------------------------------------------------- #
def test_db_url_switches_cleanly_between_local_tier1_and_rds_tier2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("POSTGRES_HOST", "localhost")
    monkeypatch.setenv("POSTGRES_PORT", "5432")
    monkeypatch.setenv("POSTGRES_DB", "stock_mlops")
    monkeypatch.setenv("POSTGRES_USER", "postgres")
    monkeypatch.setenv("POSTGRES_PASSWORD", "local_pw")
    monkeypatch.setenv("DB_HOST", "")

    assert get_database_url(read_only=False) == (
        "postgresql+psycopg2://postgres:local_pw@localhost:5432/stock_mlops"
    )

    monkeypatch.setenv("DB_HOST", "rds.internal.amazonaws.com")
    monkeypatch.setenv("DB_PORT", "5432")
    monkeypatch.setenv("DB_NAME", "stock_prod")
    monkeypatch.setenv("DB_USER", "rds_rw")
    monkeypatch.setenv("DB_PASSWORD", "rds_pw")
    monkeypatch.setenv("STREAMLIT_DB_USER", "streamlit_ro")
    monkeypatch.setenv("STREAMLIT_DB_PASSWORD", "ro_pw")

    assert get_database_url(read_only=False) == (
        "postgresql+psycopg2://rds_rw:rds_pw@rds.internal.amazonaws.com:5432/stock_prod"
    )
    assert get_database_url(read_only=True) == (
        "postgresql+psycopg2://streamlit_ro:ro_pw@rds.internal.amazonaws.com:5432/stock_prod"
    )


def test_production_deployment_files_meet_stage5_constraints() -> None:
    compose_prod = (PROJECT_ROOT / "docker-compose.prod.yml").read_text(encoding="utf-8")
    assert "AIRFLOW__CORE__LOAD_EXAMPLES" in compose_prod
    assert "SequentialExecutor" in compose_prod
    assert "DB_HOST" in compose_prod
    assert "mem_limit:" in compose_prod
    assert '"80:80"' in compose_prod

    nginx_prod = (PROJECT_ROOT / "nginx" / "prod.conf").read_text(encoding="utf-8")
    assert "listen 80;" in nginx_prod
    assert "http://dashboard:8501" in nginx_prod

    ec2_bytes = (PROJECT_ROOT / "scripts" / "setup_ec2.sh").read_bytes()
    assert b"\r\n" not in ec2_bytes, "setup_ec2.sh must use LF line endings for Ubuntu EC2"
    ec2_text = ec2_bytes.decode("utf-8")
    assert "/swapfile" in ec2_text and "2048" in ec2_text
    assert "docker-compose-plugin" in ec2_text and "git" in ec2_text

    env_example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    for required_var in (
        "AWS_ACCESS_KEY_ID=",
        "AWS_SECRET_ACCESS_KEY=",
        "AWS_REGION=",
        "S3_BUCKET_NAME=",
        "DB_HOST=",
        "DB_PORT=",
        "DB_NAME=",
        "DB_USER=",
        "DB_PASSWORD=",
    ):
        assert required_var in env_example, f"Missing {required_var} in .env.example"
