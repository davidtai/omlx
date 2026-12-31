# SPDX-License-Identifier: Apache-2.0
"""Every log file has one size limit and one age limit (omlx/logging_config.py)."""

import ast
import asyncio
import os
import re
import socket
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi import HTTPException

import omlx
from omlx import logging_config
from omlx.admin import routes as admin_routes
from omlx.cluster.pairing import PairingAuditLog
from omlx.engine.splash import _failure_summary
from omlx.settings import GlobalSettings

MB = 1024 * 1024
LINE = "line %07d " + "x" * 100
LOGS = ["server.log", "server.log.2026-01-02", "crash.log", "splash/org--model.log"]


def _fill(path: Path, size: int = 2 * MB) -> str:
    """Write numbered lines up to ``size`` bytes and return the last one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = size // (len(LINE % 0) + 1)
    path.write_text("".join(LINE % i + "\n" for i in range(count)))
    return LINE % (count - 1)


def _age(path: Path, days: float) -> None:
    modified = time.time() - days * 24 * 60 * 60
    os.utime(path, (modified, modified))


@pytest.mark.parametrize("name", LOGS)
def test_a_log_above_the_limit_keeps_its_newest_lines(tmp_path, name):
    path = tmp_path / "logs" / name
    newest = _fill(path)

    logging_config.trim_logs(tmp_path / "logs", tmp_path, 1)

    lines = path.read_text().splitlines()
    assert MB // 4 < path.stat().st_size <= MB // 2
    assert lines[-1] == newest
    assert all(re.fullmatch(r"line \d{7} x{100}", line) for line in lines)


def test_a_log_far_above_the_limit_ends_below_it(tmp_path):
    path = tmp_path / "logs" / "crash.log"
    newest = _fill(path, 9 * MB)
    logging_config.trim_logs(tmp_path / "logs", tmp_path, 1)
    assert path.stat().st_size <= MB
    assert path.read_text().splitlines()[-1] == newest


def test_the_pairing_audit_log_has_the_limit_and_stays_private(tmp_path):
    audit = PairingAuditLog(logging_config.pairing_audit_path(tmp_path))
    audit.record("join_request")
    _fill(audit.path)

    logging_config.trim_logs(tmp_path / "logs", tmp_path, 1)
    audit.record("approve_success")

    assert audit.path.stat().st_size <= MB
    assert "approve_success" in audit.path.read_text().splitlines()[-1]
    assert stat.S_IMODE(audit.path.stat().st_mode) == 0o600


def test_logs_below_the_limit_or_without_one_are_not_changed(tmp_path):
    path = tmp_path / "logs" / "server.log"
    _fill(path)
    before = path.read_bytes()
    logging_config.trim_logs(tmp_path / "logs", tmp_path, 3)
    logging_config.trim_logs(tmp_path / "logs", tmp_path, 0)
    assert path.read_bytes() == before


def test_one_log_that_cannot_be_shortened_does_not_stop_the_others(tmp_path):
    blocked, other = tmp_path / "logs/server.log", tmp_path / "logs/crash.log"
    _fill(blocked)
    _fill(other)
    blocked.chmod(0o400)
    logging_config.trim_logs(tmp_path / "logs", tmp_path, 1)
    assert blocked.stat().st_size > MB
    assert other.stat().st_size <= MB


# The server's output file is opened by its supervisor. The child inherits it,
# like Splash or native code, and writes while the server trims.
SERVER = """
import subprocess, sys
from pathlib import Path
from omlx.logging_config import trim_logs

base = Path(sys.argv[1])
child = subprocess.Popen([
    "/bin/sh", "-c",
    'i=0; while [ $i -lt 20000 ]; do echo "child $i $0"; i=$((i+1)); done',
    "y" * 100,
])
while child.poll() is None:
    trim_logs(base / "logs", base, 1)
trim_logs(base / "logs", base, 1)
print("last line", flush=True)
"""


def _run_server(tmp_path, flags, supervised):
    path = tmp_path / "output.log"
    _fill(path)
    env = {k: v for k, v in os.environ.items() if k != "OMLX_SUPERVISED"}
    if supervised:
        env["OMLX_SUPERVISED"] = "menubar"
    fd = os.open(path, os.O_WRONLY | flags)
    try:
        os.lseek(fd, 0, os.SEEK_END)
        subprocess.run(
            [sys.executable, "-c", SERVER, str(tmp_path)],
            stdout=fd,
            env=env,
            check=True,
            timeout=60,
        )
    finally:
        os.close(fd)
    return path


@pytest.mark.parametrize("flags", [0, os.O_APPEND], ids=["mac-app", "append"])
def test_supervised_output_is_trimmed_while_a_child_writes(tmp_path, flags):
    data = _run_server(tmp_path, flags, supervised=True).read_bytes()

    assert len(data) <= MB + len("last line\n")
    assert b"\0" not in data
    lines = data.decode().splitlines()
    assert lines[-1] == "last line"
    expected = re.compile(r"line \d{7} x{100}|child \d+ y{100}")
    assert [line for line in lines[:-1] if not expected.fullmatch(line)] == []


def test_output_that_a_user_redirected_is_not_changed(tmp_path):
    data = _run_server(tmp_path, 0, supervised=False).read_text()
    assert data.startswith(LINE % 0)
    assert data.count("child ") == 20000


def test_a_running_server_trims_its_logs(tmp_path):
    (tmp_path / "settings.json").write_text('{"logging": {"max_file_mb": 1}}')
    output = tmp_path / "output.log"
    logs = [output, *(tmp_path / "logs" / name for name in LOGS)]
    for path in logs:
        _fill(path)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    fd = os.open(output, os.O_WRONLY)
    os.lseek(fd, 0, os.SEEK_END)
    server = subprocess.Popen(
        [sys.executable, "-m", "omlx.cli", "serve", "--allow-stock-mlx"]
        + ["--base-path", str(tmp_path), "--port", str(port)],
        stdout=fd,
        stderr=fd,
        env={**os.environ, "HOME": str(tmp_path), "OMLX_SUPERVISED": "menubar"},
    )
    os.close(fd)
    try:
        deadline = time.monotonic() + 60
        while any(path.stat().st_size > MB for path in logs):
            assert server.poll() is None, output.read_text()[-2000:]
            assert time.monotonic() < deadline, "the logs were not trimmed"
            time.sleep(0.2)
    finally:
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


@pytest.mark.parametrize("save_to_disk", [True, False])
def test_old_logs_are_deleted(tmp_path, save_to_disk):
    for name in LOGS:
        _fill(tmp_path / name, 1000)
        _age(tmp_path / name, 8)
    recent = tmp_path / "splash" / "org--recent.log"
    foreign = tmp_path / "other-program.log"
    for path, days in ((recent, 6), (foreign, 100)):
        _fill(path, 1000)
        _age(path, days)

    logging_config.delete_old_logs(tmp_path, 7, save_to_disk)

    # While logs are saved, Python's handler deletes the server.log archives.
    kept = set(LOGS[:2]) if save_to_disk else set()
    left = set(logging_config.log_files(tmp_path))
    assert left == kept | {"splash/org--recent.log"}
    assert foreign.exists()


def test_retention_of_zero_days_keeps_every_log(tmp_path):
    _fill(tmp_path / "crash.log", 1000)
    _age(tmp_path / "crash.log", 1000)
    logging_config.delete_old_logs(tmp_path, 0, False)
    assert (tmp_path / "crash.log").exists()


def test_splash_failure_is_named_after_a_trim(tmp_path):
    path = tmp_path / "logs" / "splash" / "org--model.log"
    _fill(path)
    offset = path.stat().st_size
    with open(path, "a") as log:
        log.write("error: not enough memory\n")

    logging_config.trim_logs(tmp_path / "logs", tmp_path, 1)

    assert path.stat().st_size < offset
    assert _failure_summary(path, offset) == "error: not enough memory"


def test_admin_page_opens_only_the_listed_logs(tmp_path, monkeypatch):
    settings = GlobalSettings(base_path=tmp_path)
    monkeypatch.setattr(admin_routes, "_get_global_settings", lambda: settings)
    for name in LOGS:
        _fill(tmp_path / "logs" / name, 1000)
    (tmp_path / "logs" / "other.log").write_text("secret")
    (tmp_path / "settings.json").write_text("secret")

    def get(name=None):
        return asyncio.run(admin_routes.get_logs(lines=10, file=name, is_admin=True))

    assert sorted(get()["available_files"]) == sorted(LOGS)
    assert get()["log_file"] == "server.log"
    splash = get("splash/org--model.log")
    assert splash["log_file"] == "splash/org--model.log"
    assert "line 0000000" in splash["logs"]
    for name in ("other.log", "../settings.json", "splash/../../settings.json"):
        with pytest.raises(HTTPException) as error:
            get(name)
        assert error.value.status_code == 404


# Files that omlx/ opens for appending. A log belongs in log_files(),
# pairing_audit_path() or _supervised_output() of omlx/logging_config.py.
APPENDED_FILES = {
    "cli.py": 1,  # crash.log
    "cluster/pairing.py": 1,  # pairing-audit.jsonl
    "cluster/ssh_keys.py": 2,  # authorized_keys and known_hosts: not logs
    "engine/splash.py": 1,  # splash/<model>.log
    "logging_config.py": 2,  # server.log and the supervisor's file
}


def _opens_for_appending(node: ast.AST) -> bool:
    if isinstance(node, ast.Attribute):
        return node.attr == "O_APPEND"
    if not isinstance(node, ast.Call):
        return False
    name = getattr(node.func, "attr", getattr(node.func, "id", ""))
    if name.endswith("FileHandler"):
        return True
    values = [*node.args, *(k.value for k in node.keywords if k.arg == "mode")]
    return name in {"open", "fdopen", "FileIO"} and any(
        isinstance(value, ast.Constant)
        and isinstance(value.value, str)
        and re.fullmatch(r"a[bt+]*", value.value)
        for value in values
    )


def test_every_file_opened_for_appending_has_an_owner():
    root = Path(omlx.__file__).parent
    found = {}
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        count = sum(map(_opens_for_appending, ast.walk(ast.parse(text))))
        if count:
            found[path.relative_to(root).as_posix()] = count
    assert found == APPENDED_FILES


@pytest.mark.parametrize(
    "code",
    [
        "open(p, 'a')",
        "p.open('ab')",
        "open(p, mode='a+')",
        "os.open(p, os.O_WRONLY | os.O_APPEND)",
        "logging.FileHandler(p)",
        "RotatingFileHandler(p)",
    ],
)
def test_the_owner_check_sees_each_way_to_append(code):
    assert any(map(_opens_for_appending, ast.walk(ast.parse(code))))
