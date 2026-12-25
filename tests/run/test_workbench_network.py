import socket
import ssl
import subprocess
import sys
from pathlib import Path

import pytest

from minisweagent.environments import egress_relay
from minisweagent.environments.allowlist import NetworkPolicy, gateway, public_address
from minisweagent.run.utilities.workbench_session import Session, get_workbench_config
from minisweagent.run.utilities.workbench_workspace import WorkbenchConfig, Workspace


def test_network_policy_and_address_validation(tmp_path: Path) -> None:
    assert NetworkPolicy().mode == "none"
    for name in ("*.example.org", "127.0.0.1", "localhost", "user@host.example", "host.example:443", "a.b/c"):
        with pytest.raises(ValueError):
            NetworkPolicy(mode="allowlist", allowed_domains=[name])
    with pytest.raises(ValueError):
        NetworkPolicy(mode="allowlist")
    with pytest.raises(ValueError):
        NetworkPolicy(mode="allowlist", allowed_domains=["pypi.org"], allowed_ports=[80])
    assert public_address("1.1.1.1")
    for ip in ("127.0.0.1", "0.0.0.0", "10.0.0.1", "169.254.169.254", "100.64.1.1", "224.1.1.1", "168.63.129.16"):
        assert not public_address(ip)
    settings = get_workbench_config(["sandbox"])["workbench"]
    config = WorkbenchConfig(storage_dir=tmp_path, **settings)
    assert config.network.mode == "allowlist" and "pypi.org" in config.network.allowed_domains
    workspace = Workspace(tmp_path, config, {}, {})
    assert "--network=none" in workspace.env.config.run_args
    assert workspace.env.config.env["HTTPS_PROXY"] == "http://127.0.0.1:18080"
    with pytest.raises(ValueError, match="Docker"):
        Workspace(tmp_path, config.model_copy(update={"backend": "local"}), {}, {})


def test_proxy_denies_unlisted_tunnels_and_cross_host_requests() -> None:
    policy = NetworkPolicy(mode="allowlist", allowed_domains=["PyPI.org"])
    with gateway(policy) as directory:
        assert not (directory.parent / "key.pem").exists()
        with subprocess.Popen(
            [sys.executable, "-I", egress_relay.__file__, directory / "proxy.sock", "0", "30"],
            stdout=subprocess.PIPE,
            text=True,
        ) as process:
            try:
                address = ("127.0.0.1", int(process.stdout.readline()))
                for target in ("pypi.org.evil.example:443", "sub.pypi.org:443", "pypi.org:80", "127.0.0.1:443"):
                    with socket.create_connection(address, timeout=3) as client:
                        client.sendall(f"CONNECT {target} HTTP/1.1\r\n\r\n".encode())
                        assert client.recv(4096).startswith(b"HTTP/1.1 403")
                tls = ssl.create_default_context(cafile=str(directory / "ca.pem"))
                for request in (b"GET / HTTP/1.1\r\nHost: other.org", b"POST / HTTP/1.1\r\nHost: pypi.org"):
                    with socket.create_connection(address, timeout=3) as client:
                        client.sendall(b"CONNECT pypi.org:443 HTTP/1.1\r\n\r\n")
                        assert client.recv(4096).startswith(b"HTTP/1.1 200")
                        with tls.wrap_socket(client, server_hostname="pypi.org") as secure:
                            secure.sendall(request + b"\r\n\r\n")
                            assert secure.recv(4096).startswith(b"HTTP/1.1 403")
            finally:
                process.terminate()
    assert not directory.exists()


def test_docker_allowlist_on_restart(tmp_path: Path, container_executable: str) -> None:
    config = WorkbenchConfig(storage_dir=tmp_path, **get_workbench_config(["sandbox"])["workbench"])
    env = Workspace(tmp_path, config, {}, {}).env
    env.config.executable = container_executable
    try:
        for _ in range(2):
            env.ensure_ready()
            assert env.execute({"command": "cat /proc/net/route | wc -l"})["output"].strip() == "1"
            result = env.execute(
                {
                    "command": """python3 -c 'import socket
s = socket.create_connection(("127.0.0.1", 18080))
s.sendall(b"CONNECT example.org:443 HTTP/1.1\\r\\n\\r\\n")
print(s.recv(4096))'"""
                }
            )
            assert "403 Forbidden" in result["output"]
            env.release()
    finally:
        env.release()


def test_restore_applies_current_network_policy(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    config = get_workbench_config(["model.model_name=openai/test"])
    config["workbench"] = {
        "backend": "docker",
        "docker_image": "python:3.12-slim",
        "storage_dir": tmp_path / "storage",
        "network": {"mode": "allowlist", "allowed_domains": ["docs.python.org"]},
    }
    session = Session(root, config)
    assert "HTTPS_PROXY" in session.workspace.env.config.env
    config["workbench"]["network"] = {"mode": "none"}
    restored = Session.restore(session.directory, config)
    assert restored.config.network.mode == "none"
    restored._initialize()
    assert "HTTPS_PROXY" not in restored.workspace.env.config.env
    assert "--network=none" in restored.workspace.env.config.run_args
