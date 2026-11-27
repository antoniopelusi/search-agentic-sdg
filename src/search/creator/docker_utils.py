"""
Docker helpers for validating generated generator packages.

Used by the SDG Creator (import check) and by the experiment harness (``/generate`` smoke test).

Security posture of the containers started here:

* images come from the Red Hat registry (default ``ubi10/python-312-minimal``) and run as a non-root user,
* the root filesystem is read-only (a small tmpfs is mounted on ``/tmp``), all capabilities are dropped and
  ``no-new-privileges`` is set,
* the import check runs with networking disabled,
* the service smoke test publishes its port on ``127.0.0.1`` only.
"""

from __future__ import annotations

import logging
import os
import textwrap
import time
import uuid
from pathlib import Path
from typing import Any

import docker
import docker.context
import docker.context.api
import docker.errors
import httpx

logger = logging.getLogger(__name__)

DEFAULT_BASE_IMAGE = "registry.access.redhat.com/ubi10/python-312-minimal:latest"
PACKAGE_NAME = "sdg_package"
"""Name under which the generated package is importable inside the container."""
WORKDIR = "/opt/app-root/src"
CONTAINER_PORT = 8080

REQUIREMENTS = """
langgraph>=1.0.0
langchain>=1.0.0
langchain-core>=1.0.0
langchain-litellm>=0.1.0
pydantic>=2.0.0
litellm>=1.0.0
fastapi>=0.110.0
uvicorn>=0.29.0
""".strip()

_RUNTIME_KWARGS: dict[str, Any] = {
    "read_only": True,
    "cap_drop": ["ALL"],
    "security_opt": ["no-new-privileges"],
    "tmpfs": {"/tmp": "rw,size=128m"},
    "mem_limit": "2g",
}

_BASE_ENV = {
    "HOME": "/tmp",
    "PYTHONDONTWRITEBYTECODE": "1",
    "LITELLM_LOCAL_MODEL_COST_MAP": "True",
}


def dockerfile_text(base_image: str) -> str:
    """Return the Dockerfile used to build the validation image."""
    return textwrap.dedent(f"""
        FROM {base_image}
        USER 1001
        WORKDIR {WORKDIR}
        COPY --chown=1001:0 requirements.txt .
        RUN pip install --no-cache-dir -r requirements.txt
        COPY --chown=1001:0 . {PACKAGE_NAME}/
        """).strip()


def write_package(output_dir: Path, files: dict[str, str], base_image: str = DEFAULT_BASE_IMAGE) -> None:
    """Write generated files plus ``__init__.py``, ``requirements.txt`` and ``Dockerfile`` to ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, source in files.items():
        (output_dir / name).write_text(source, encoding="utf-8")
    (output_dir / "__init__.py").write_text("", encoding="utf-8")
    (output_dir / "requirements.txt").write_text(REQUIREMENTS + "\n", encoding="utf-8")
    (output_dir / "Dockerfile").write_text(dockerfile_text(base_image) + "\n", encoding="utf-8")


def new_image_tag() -> str:
    """Unique tag so concurrent runs never overwrite each other's images."""
    return f"sdg-creator-validation:{uuid.uuid4().hex[:12]}"


def get_client(timeout: int = 900) -> docker.DockerClient:
    """
    Return a Docker client.

    ``docker.from_env`` ignores Docker CLI contexts (Colima, Rancher Desktop, ...), so when
    ``DOCKER_HOST`` is unset the endpoint of the active context is used.
    """
    if not os.environ.get("DOCKER_HOST"):
        try:
            context = docker.context.Context.load_context(docker.context.api.get_current_context_name())
            host = context.Host if context is not None else None
        except (docker.errors.DockerException, OSError, ValueError):
            host = None
        if host and host.startswith("unix://"):
            return docker.DockerClient(base_url=host, timeout=timeout)
    return docker.from_env(timeout=timeout)


def build_image(client: docker.DockerClient, output_dir: Path, tag: str) -> str | None:
    """Build the validation image. Returns ``None`` on success, otherwise the build log."""
    try:
        _image, build_logs = client.images.build(path=str(output_dir), tag=tag, rm=True)
        for chunk in build_logs:
            if isinstance(chunk, dict) and "stream" in chunk:
                logger.debug("  build: %s", chunk["stream"].rstrip())
        return None
    except docker.errors.BuildError as exc:
        return "\n".join(chunk.get("stream", "") or chunk.get("error", "") for chunk in exc.build_log if isinstance(chunk, dict)) or str(exc)


_STARTUP_CHECK = textwrap.dedent(f"""
    import runpy
    import uvicorn
    from uvicorn.importer import import_from_string

    import {PACKAGE_NAME}.run
    print("import OK")

    def _fake_run(app, *args, **kwargs):
        # The real container starts the service with `python -m {PACKAGE_NAME}.run`; an import string such
        # as "run:app" cannot be resolved in that layout, so resolve it here exactly as uvicorn would.
        if isinstance(app, str):
            import_from_string(app)

    uvicorn.run = _fake_run
    runpy.run_module("{PACKAGE_NAME}.run", run_name="__main__")
    print("startup OK")
""")


def run_import_check(client: docker.DockerClient, tag: str) -> str | None:
    """
    Import the generated service and exercise its ``__main__`` block (with ``uvicorn.run`` stubbed) inside a
    locked-down container. Returns ``None`` on success, else stderr.
    """
    try:
        client.containers.run(
            tag,
            command=["python", "-c", _STARTUP_CHECK],
            remove=True,
            stdout=True,
            stderr=True,
            network_mode="none",
            environment={**_BASE_ENV, "SDG_MODEL": "fake-model", "SDG_API_BASE": "http://localhost"},
            **_RUNTIME_KWARGS,
        )
        return None
    except docker.errors.ContainerError as exc:
        stderr = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else str(exc.stderr)
        return stderr or str(exc)


def remove_image(client: docker.DockerClient, tag: str) -> None:
    try:
        client.images.remove(tag, force=True)
    except docker.errors.DockerException:
        logger.debug("Could not remove image %s", tag)


def serve_and_generate(
    client: docker.DockerClient,
    tag: str,
    env: dict[str, str],
    n_records: int = 5,
    instructions: str = "",
    startup_timeout: float = 90.0,
    request_timeout: float = 0.0,  # 0 = scale with n_records (see below)
) -> dict[str, Any]:
    """
    Start the generated service, call ``/health`` then ``/generate`` and return the outcome.

    ``env`` must provide ``SDG_MODEL``, ``SDG_API_BASE`` and any API key.  The port is published on
    ``127.0.0.1`` only; inside the container the service binds ``0.0.0.0`` (``SDG_HOST``) so the published
    port is reachable.  Secrets in ``env`` are never logged.

    ``request_timeout`` defaults to a budget that scales with the requested record count
    (60 s per record, at least 600 s): generation is sequential under the dedup-by-rejection
    contract, and a fixed 600 s is too small for multi-entity packages at n=200 (a
    rejection-heavy seed was observed to exceed 25 s per record).
    """
    result: dict[str, Any] = {"health_ok": False, "generate_ok": False, "records": [], "status_code": None, "error": None, "seconds": 0.0}
    container = None
    t0 = time.perf_counter()
    try:
        container = client.containers.run(
            tag,
            command=["python", "-m", f"{PACKAGE_NAME}.run"],
            detach=True,
            ports={f"{CONTAINER_PORT}/tcp": ("127.0.0.1", None)},
            environment={**_BASE_ENV, **env, "PORT": str(CONTAINER_PORT), "SDG_HOST": "0.0.0.0"},
            **_RUNTIME_KWARGS,
        )
        host_port = None
        deadline = time.monotonic() + startup_timeout
        while time.monotonic() < deadline:
            container.reload()
            bindings = container.attrs.get("NetworkSettings", {}).get("Ports", {}).get(f"{CONTAINER_PORT}/tcp")
            if bindings:
                host_port = bindings[0]["HostPort"]
                try:
                    if httpx.get(f"http://127.0.0.1:{host_port}/health", timeout=2.0).status_code == 200:
                        result["health_ok"] = True
                        break
                except httpx.HTTPError:
                    pass
            if container.status in ("exited", "dead"):
                break
            time.sleep(1.0)

        if not result["health_ok"]:
            result["error"] = "service did not become healthy: " + _tail(container)
            return result

        if request_timeout <= 0:
            request_timeout = max(600.0, 60.0 * n_records)
        response = httpx.post(
            f"http://127.0.0.1:{host_port}/generate",
            json={"n_records": n_records, "instructions": instructions},
            timeout=request_timeout,
        )
        result["status_code"] = response.status_code
        if response.status_code == 200:
            records = response.json().get("records", [])
            result["records"] = records if isinstance(records, list) else []
            result["generate_ok"] = bool(result["records"])
            if not result["generate_ok"]:
                result["error"] = "empty records"
        else:
            result["error"] = f"HTTP {response.status_code}: {response.text[:500]}"
    except (docker.errors.DockerException, httpx.HTTPError, ValueError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        result["seconds"] = time.perf_counter() - t0
        if container is not None:
            if result["error"]:
                result["error"] += "\n--- container log tail ---\n" + _tail(container)
            try:
                container.remove(force=True)
            except docker.errors.DockerException:
                pass
    return result


def _tail(container: Any, lines: int = 30) -> str:
    try:
        return container.logs(tail=lines).decode("utf-8", "replace")
    except docker.errors.DockerException:
        return ""
