"""Bounded CPU task execution. No model text is executed by a host shell.

The only mutable guest mounts are size-limited tmpfs. Workspace snapshots cross
the boundary as regular-file data after the container is paused; nothing from
the guest is imported or executed by the supervisor.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import PurePosixPath
import selectors
import subprocess
import tarfile
import time
import uuid

MAX_FILE = 1 << 20
MAX_WORK = 16 << 20
MAX_ARCHIVE = 24 << 20
MAX_FILES = 256
MAX_OUTPUT = 1 << 20
GUEST_ENV = ["PATH=/usr/local/bin:/usr/bin:/bin", "HOME=/tmp", "LANG=C.UTF-8",
             "PYTHONHASHSEED=0", "PYTHONDONTWRITEBYTECODE=1"]
IMPORT_WORKSPACE = '''import io, os, sys, tarfile
data = sys.stdin.buffer.read(25165825)
assert len(data) <= 25165824
os.umask(0o022)
os.mkdir("/work/task", 0o755)
with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as archive:
    for item in archive:
        assert item.isfile() and not item.islnk() and not item.issym()
        assert not item.name.startswith("/") and ".." not in item.name.split("/")
        path = "/work/task/" + item.name
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "xb") as target:
            target.write(archive.extractfile(item).read())
        os.utime(path, (0, 0))
for directory, _, _ in os.walk("/work", topdown=False):
    os.utime(directory, (0, 0))
'''


class BoundaryError(RuntimeError):
    pass


def relative_name(name):
    if not isinstance(name, str) or not name or "\\" in name or "\x00" in name:
        raise BoundaryError("invalid workspace path")
    while name.startswith("./"):
        name = name[2:]
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or len(p.parts) > 8 or p.as_posix() != name:
        raise BoundaryError("workspace path escapes its root or is not canonical")
    if len(name.encode("utf-8")) > 240 or name == ".":
        raise BoundaryError("workspace path is too long or empty")
    return name


def validate_workspace(files):
    if not isinstance(files, dict) or len(files) > MAX_FILES:
        raise BoundaryError("workspace file-count limit")
    total = 0
    for name, value in files.items():
        relative_name(name)
        if not isinstance(value, bytes) or len(value) > MAX_FILE:
            raise BoundaryError("workspace file-size/type limit")
        if any(parent.as_posix() in files for parent in PurePosixPath(name).parents if str(parent) != "."):
            raise BoundaryError("workspace file/directory collision")
        total += len(value)
    if total > MAX_WORK:
        raise BoundaryError("workspace byte limit")
    return files


def workspace_digest(files):
    validate_workspace(files)
    entries = {k: hashlib.sha256(v).hexdigest() for k, v in sorted(files.items())}
    return hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def pack_workspace(files):
    validate_workspace(files)
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for name, value in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size, info.mode, info.uid, info.gid, info.mtime = len(value), 0o644, 65534, 65534, 0
            archive.addfile(info, io.BytesIO(value))
    return stream.getvalue()


def unpack_workspace(data, *, root=None):
    if len(data) > MAX_ARCHIVE:
        raise BoundaryError("workspace archive limit")
    if root is not None:
        relative_name(root)
    root_seen = root is None
    files, seen, total = {}, set(), 0
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as archive:
        for index, item in enumerate(archive):
            if index > MAX_FILES * 9:
                raise BoundaryError("workspace archive entry limit")
            if item.isdir() and item.name.rstrip("/") in (".", ""):
                continue
            name = relative_name(item.name.rstrip("/") if item.isdir() else item.name)
            if name in seen:
                raise BoundaryError("duplicate workspace archive entry")
            seen.add(name)
            if root is not None:
                if name == root:
                    if not item.isdir():
                        raise BoundaryError("workspace root must remain a directory")
                    root_seen = True
                    continue
                if not name.startswith(root + "/"):
                    raise BoundaryError("workspace archive contains data outside the task root")
                name = relative_name(name[len(root) + 1:])
            if item.isdir():
                continue
            if not item.isfile() or item.issym() or item.islnk() or item.size < 0:
                raise BoundaryError("workspace permits regular files only; links/devices/FIFOs rejected")
            total += item.size
            if item.size > MAX_FILE or total > MAX_WORK or len(files) >= MAX_FILES:
                raise BoundaryError("workspace archive data limit")
            member = archive.extractfile(item)
            value = member.read(MAX_FILE + 1)
            if len(value) != item.size:
                raise BoundaryError("truncated workspace archive")
            files[name] = value
    if not root_seen:
        raise BoundaryError("workspace root missing from archive")
    return validate_workspace(files)


def bounded_process(argv, *, data=b"", timeout=30, limit=MAX_OUTPUT):
    """Drain both pipes while feeding stdin; absolute deadline and aggregate cap."""
    process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, close_fds=True)
    start, sent, out, err = time.monotonic(), 0, bytearray(), bytearray()
    poll = selectors.DefaultSelector()
    for stream, role in ((process.stdout, "out"), (process.stderr, "err")):
        os.set_blocking(stream.fileno(), False)
        poll.register(stream, selectors.EVENT_READ, role)
    if data:
        os.set_blocking(process.stdin.fileno(), False)
        poll.register(process.stdin, selectors.EVENT_WRITE, "in")
    else:
        process.stdin.close()
    try:
        while poll.get_map():
            remaining = timeout - (time.monotonic() - start)
            if remaining <= 0:
                raise TimeoutError("bounded subprocess deadline")
            for key, _ in poll.select(min(0.1, remaining)):
                if key.data == "in":
                    try:
                        sent += os.write(key.fd, data[sent:sent + 65536])
                    except BlockingIOError:
                        continue
                    except BrokenPipeError:
                        sent = len(data)
                    if sent == len(data):
                        poll.unregister(key.fileobj)
                        key.fileobj.close()
                    continue
                try:
                    chunk = os.read(key.fd, 65536)
                except BlockingIOError:
                    continue
                if not chunk:
                    poll.unregister(key.fileobj)
                    continue
                (out if key.data == "out" else err).extend(chunk)
                if len(out) + len(err) > limit:
                    raise BoundaryError("subprocess output limit")
        code = process.wait(timeout=max(0.1, timeout - (time.monotonic() - start)))
        return code, bytes(out), bytes(err)
    finally:
        poll.close()
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)
        for stream in (process.stdin, process.stdout, process.stderr):
            stream.close()


class Sandbox:
    def __init__(self, image):
        code, out, _ = bounded_process(["docker", "image", "inspect", image, "--format", "{{.Id}}"], timeout=15)
        self.image = out.decode().strip()
        if code or len(self.image) != 71 or not self.image.startswith("sha256:"):
            raise BoundaryError("explicit preinstalled CPU image required; harness never pulls images")

    @staticmethod
    def _checked(argv, **kwargs):
        code, out, err = bounded_process(argv, **kwargs)
        if code:
            raise BoundaryError("Docker operation failed: " + err.decode(errors="replace")[:600])
        return out

    @staticmethod
    def _inspect_optional(kind, name):
        argv = ['docker', 'inspect', '--type', 'container', name] if kind == 'container' else ['docker', 'volume', 'inspect', name]
        code, out, err = bounded_process(argv, timeout=10)
        if code == 0:
            return json.loads(out)[0]
        errors = {prefix + label + ': ' + name.lower()
                  for prefix in ('error: ', 'error response from daemon: ')
                  for label in (('no such object', 'no such container') if kind == 'container' else ('no such volume',))}
        if kind == 'volume':
            errors.add('error response from daemon: get ' + name.lower() + ': no such volume')
        if code == 1 and out.strip() == b'[]' and err.decode().strip().lower() in errors:
            return None
        raise BoundaryError('Docker inspection unavailable; do not infer resource absence')

    def run(self, files, argv, *, stdin=b"", timeout=20):
        validate_workspace(files)
        if not argv or not all(isinstance(x, str) and "\x00" not in x for x in argv):
            raise BoundaryError("invalid guest argv")
        started, token = time.monotonic(), uuid.uuid4().hex
        deadline = started + timeout
        def remaining(cap):
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError('sandbox wall deadline')
            return min(cap, left)
        name, cid = "gcn-agentops-" + token, None
        volume = "gcn-agentops-data-" + token
        volume_attempted = container_attempted = False
        create = ["docker", "create", "--name", name, "--hostname=agentops", "--label", "gcn.agentops=" + token,
                  "--network=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
                  "--pids-limit=64", "--memory=384m", "--memory-swap=384m", "--cpus=1",
                  "--ulimit", "nofile=128:128", "--ulimit", "fsize=16777216:16777216",
                  "--log-driver=none", "--mount", "type=volume,src=" + volume + ",dst=/work,volume-nocopy",
                  "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=16m,mode=1777", "--workdir=/work",
                  "--user=0:0", "--entrypoint=/usr/bin/env", self.image, "-i", *GUEST_ENV,
                  "python3", "-I", "-S", "-c", "import time; time.sleep(3600)"]
        result = None
        try:
            volume_attempted = True
            created = self._checked(["docker", "volume", "create", "--driver", "local", "--label", "gcn.agentops=" + token,
                                    "--opt", "type=tmpfs", "--opt", "device=tmpfs", "--opt",
                                    "o=size=32m,uid=65534,gid=65534,mode=0700,nosuid,nodev", volume], timeout=remaining(20))
            if created.decode().strip() != volume:
                raise BoundaryError("created workspace volume identity mismatch")
            container_attempted = True
            cid = self._checked(create, timeout=remaining(20)).decode().strip()
            if len(cid) != 64 or any(c not in "0123456789abcdef" for c in cid):
                raise BoundaryError("invalid created-container identity")
            self._checked(["docker", "start", cid], timeout=remaining(20))
            state = json.loads(self._checked(["docker", "inspect", "--type", "container", cid], timeout=remaining(10)))[0]
            host = state["HostConfig"]
            if (state["Image"] != self.image or state["Config"]["Labels"].get("gcn.agentops") != token or
                    host["NetworkMode"] != "none" or not host["ReadonlyRootfs"] or host["Privileged"] or
                    host.get("Binds") or host.get("Devices") or host.get("DeviceRequests") or
                    not any("no-new-privileges" in x for x in host["SecurityOpt"])):
                raise BoundaryError("actual sandbox isolation differs from requested policy")
            work = [mount for mount in state.get('Mounts', []) if mount.get('Destination') == '/work']
            if (len(work) != 1 or work[0].get('Type') != 'volume' or work[0].get('Name') != volume or
                    any(m.get('Destination') not in ('/work', '/tmp') for m in state.get('Mounts', []))):
                raise BoundaryError('unexpected sandbox mount')
            volume_info = json.loads(self._checked(['docker', 'volume', 'inspect', volume], timeout=remaining(10)))[0]
            if volume_info.get('Driver') != 'local' or volume_info.get('Options') != {
                    'type': 'tmpfs', 'device': 'tmpfs', 'o': 'size=32m,uid=65534,gid=65534,mode=0700,nosuid,nodev'}:
                raise BoundaryError('workspace is not the bounded tmpfs volume')
            self._checked(["docker", "exec", "-i", "--user", "65534:65534", cid,
                           "/usr/bin/env", "-i", *GUEST_ENV, "python3", "-I", "-S", "-c", IMPORT_WORKSPACE],
                          data=pack_workspace(files), timeout=remaining(20))
            execute = ["docker", "exec", "-i", "--user", "65534:65534", "--workdir", "/work/task", cid,
                       "/usr/bin/env", "-i", *GUEST_ENV, *argv]
            exec_start = time.monotonic()
            code, out, err = bounded_process(execute, data=stdin, timeout=remaining(timeout))
            exec_s = time.monotonic() - exec_start
            self._checked(["docker", "pause", cid], timeout=remaining(10))
            archive = self._checked(["docker", "cp", cid + ":/work/.", "-"], timeout=remaining(20), limit=MAX_ARCHIVE)
            # Archive the immutable mount root, not a guest-replaceable child.
            updated = unpack_workspace(archive, root="task")
            result = {"exit_code": code, "stdout": out.decode("utf-8", errors="replace"),
                      "stderr": err.decode("utf-8", errors="replace"), "exec_s": exec_s,
                      "workspace": updated, "timeout": False}
        finally:
            if container_attempted:
                state = self._inspect_optional('container', name)
                if state is not None:
                    if ((cid is not None and state.get('Id') != cid) or state.get('Image') != self.image or
                            state.get('Config', {}).get('Labels', {}).get('gcn.agentops') != token):
                        raise BoundaryError('refusing cleanup of foreign container')
                    self._checked(['docker', 'rm', '-f', state['Id']], timeout=20)
                    if self._inspect_optional('container', name) is not None:
                        raise BoundaryError('owned container remained after cleanup')
            if volume_attempted:
                mounted = self._inspect_optional('volume', volume)
                if mounted is not None:
                    if mounted.get('Name') != volume or mounted.get('Labels', {}).get('gcn.agentops') != token:
                        raise BoundaryError('refusing cleanup of foreign workspace volume')
                    self._checked(['docker', 'volume', 'rm', volume], timeout=20)
                    if self._inspect_optional('volume', volume) is not None:
                        raise BoundaryError('owned workspace volume remained after cleanup')
        if result is not None:
            result["wall_s"] = time.monotonic() - started
        return result

    def shell(self, files, command, timeout=20):
        if not isinstance(command, str) or not command.strip() or len(command.encode()) > 16384 or "\x00" in command:
            raise ValueError("shell command must contain 1..16384 bytes")
        return self.run(files, ["/bin/sh", "-c", command], timeout=timeout)
