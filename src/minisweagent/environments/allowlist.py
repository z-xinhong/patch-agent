"""Per-container HTTPS download gateway with an isolated, read-only relay mount."""

import re
import socket
import socketserver
import ssl
import subprocess
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from ipaddress import IPv4Address
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore, Thread
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from minisweagent.environments.docker import DockerEnvironment

_DOMAIN = re.compile(r"(?=.{1,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}")
_DENIED = b"HTTP/1.1 403 Forbidden\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"
_PROXY = "http://127.0.0.1:18080"
_CERT = "/run/mini-egress/ca.pem"
PROXY_ENV = {
    "HTTPS_PROXY": _PROXY,
    "https_proxy": _PROXY,
    "HTTP_PROXY": _PROXY,
    "http_proxy": _PROXY,
    "NO_PROXY": "",
    "no_proxy": "",
    "PIP_CERT": _CERT,
    "SSL_CERT_FILE": _CERT,
    "REQUESTS_CA_BUNDLE": _CERT,
    "CURL_CA_BUNDLE": _CERT,
    "NODE_EXTRA_CA_CERTS": _CERT,
}


class NetworkPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["none", "allowlist"] = "none"
    allowed_domains: list[str] = Field(default_factory=list, max_length=64)
    allowed_ports: list[Literal[443]] = Field(default_factory=lambda: [443], min_length=1, max_length=1)

    @model_validator(mode="after")
    def validate_domains(self) -> "NetworkPolicy":
        if self.mode == "allowlist" and not self.allowed_domains:
            raise ValueError("allowlist requires at least one HTTPS domain")
        self.allowed_domains = sorted({name.lower() for name in self.allowed_domains})
        if any(not _DOMAIN.fullmatch(name) for name in self.allowed_domains):
            raise ValueError("Use exact DNS names without IP addresses, wildcards, ports or paths")
        return self


def public_address(address: str) -> bool:
    ip = IPv4Address(address)
    return ip.is_global and not ip.is_multicast and not ip.is_reserved and address != "168.63.129.16"


def read_headers(stream: socket.socket) -> list[bytes]:
    data = bytearray()
    while len(data) < 16384:
        chunk = stream.recv(4096)
        if not chunk:
            break
        data.extend(chunk)
        if b"\r\n\r\n" in data:
            if data.endswith(b"\r\n\r\n") and data.count(b"\r\n\r\n") == 1:
                return bytes(data[:-4]).split(b"\r\n")
            break
    return [b""]


class Download(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        self.request.settimeout(15)
        line = read_headers(self.request)[0]
        match = re.fullmatch(rb"CONNECT ([a-zA-Z0-9.-]+):443 HTTP/1\.[01]", line)
        host = match[1].decode("ascii").lower() if match else ""
        if host not in self.server.domains:
            self.request.sendall(_DENIED)
            return
        self.request.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
        with self.server.downstream.wrap_socket(self.request, server_side=True) as client:
            self.download(client, host)

    def download(self, client: ssl.SSLSocket, host: str) -> None:
        line, *headers = read_headers(client)
        request = re.fullmatch(rb"(GET|HEAD) (/[!-~]*) HTTP/1\.[01]", line)
        hosts = [h.partition(b":")[2].strip().lower() for h in headers if h.lower().startswith(b"host:")]
        if not request or hosts not in ([host.encode()], [f"{host}:443".encode()]):
            client.sendall(_DENIED)
            return
        addresses = socket.getaddrinfo(host + ".", 443, socket.AF_INET, socket.SOCK_STREAM)
        if not addresses or not all(public_address(entry[4][0]) for entry in addresses):
            client.sendall(_DENIED)
            return
        # Pin the checked address. Rebuild one request, never forward a tunnel or client credentials.
        with socket.socket() as remote:
            remote.settimeout(20)
            remote.connect(addresses[0][4])
            with self.server.upstream.wrap_socket(remote, server_hostname=host) as upstream:
                upstream.sendall(
                    request[1]
                    + b" "
                    + request[2]
                    + b" HTTP/1.1\r\nHost: "
                    + host.encode()
                    + b"\r\nUser-Agent: mini-workbench/1\r\nAccept: */*\r\nConnection: close\r\n\r\n"
                )
                while chunk := upstream.recv(65536):
                    client.sendall(chunk)


class Gateway(socketserver.ThreadingMixIn, socketserver.TCPServer):
    address_family = getattr(socket, "AF_UNIX", None)
    daemon_threads = True

    def __init__(self, directory: Path, domains: list[str]):
        self.slots = BoundedSemaphore(16)
        self.domains = frozenset(domains)
        cert, key = directory / "ca.pem", directory.parent / "key.pem"
        subprocess.run(
            [
                "openssl",
                "req",
                "-x509",
                "-newkey",
                "ec",
                "-pkeyopt",
                "ec_paramgen_curve:P-256",
                "-nodes",
                "-days",
                "1",
                "-subj",
                "/CN=mini-workbench",
                "-addext",
                "subjectAltName=" + ",".join("DNS:" + domain for domain in domains),
                "-keyout",
                str(key),
                "-out",
                str(cert),
            ],
            check=True,
            capture_output=True,
            timeout=10,
        )
        self.downstream = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self.downstream.load_cert_chain(cert, key)
        key.unlink()
        self.upstream = ssl.create_default_context()
        super().__init__(str(directory / "proxy.sock"), Download)

    def process_request(self, request: socket.socket, client_address: str) -> None:
        if self.slots.acquire(blocking=False):
            super().process_request(request, client_address)
        else:
            request.close()

    def process_request_thread(self, request: socket.socket, client_address: str) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


@contextmanager
def gateway(policy: NetworkPolicy) -> Iterator[Path]:
    if not Gateway.address_family or policy.mode != "allowlist" or not policy.allowed_domains:
        raise ValueError("HTTPS gateway requires Unix sockets and a non-empty allowlist")
    with TemporaryDirectory(prefix="mini-egress-") as root:
        directory = Path(root) / "public"
        directory.mkdir()
        with Gateway(directory, policy.allowed_domains) as server:
            worker = Thread(target=server.serve_forever, args=(0.05,), daemon=True)
            worker.start()
            try:
                yield directory
            finally:
                server.shutdown()
                worker.join()


class AllowlistEnvironment(DockerEnvironment):
    def __init__(self, *, policy: NetworkPolicy, **kwargs):
        self.services = ExitStack()
        self.policy = policy
        super().__init__(**kwargs)
        self.config.env.update(PROXY_ENV)

    def _start_container(self) -> None:
        self.services.close()
        with ExitStack() as resources:
            directory = resources.enter_context(gateway(self.policy))
            (directory / "relay.py").write_bytes(Path(__file__).with_name("egress_relay.py").read_bytes())
            super()._start_container(
                mounts=("--volume", f"{directory}:/run/mini-egress:ro"),
                command=["python3", "-I", "/run/mini-egress/relay.py", "/run/mini-egress/proxy.sock", "18080", "7200"],
            )
            with ExitStack() as startup:
                startup.callback(super().release)
                subprocess.run(
                    [
                        self.config.executable,
                        "exec",
                        self.container_id,
                        "python3",
                        "-I",
                        "-c",
                        "import time, pathlib\nwhile not pathlib.Path('/tmp/.mini-egress-ready').exists(): time.sleep(.02)",
                    ],
                    check=True,
                    timeout=10,
                    capture_output=True,
                )
                startup.pop_all()
            self.services = resources.pop_all()

    def release(self) -> None:
        try:
            super().release()
        finally:
            self.services.close()

    def cleanup(self) -> None:
        if hasattr(self, "services"):
            self.services.close()
        super().cleanup()
