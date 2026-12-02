#!/usr/bin/env python3
"""Local TCP forwarder: http://127.0.0.1:<ports> -> REMOTE_HOST:<ports>.

Bypasses local system HTTP proxies and provides a
Secure Context (127.0.0.1) so Chrome enables 22 FPS WebCodecs VideoDecoder.
"""
from __future__ import annotations

import asyncio
import os
import socket
import sys

REMOTE_HOST = os.environ.get("REMOTE_HOST") or os.environ.get("M4_HOST") or os.environ.get("NAS_HOST") or "127.0.0.1"
LOCAL_HOST = "127.0.0.1"
FORWARD_PORTS = tuple(
    int(p.strip())
    for p in os.environ.get("FORWARD_PORTS", "8765").split(",")
    if p.strip()
)


async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while True:
            data = await reader.read(65536)
            if not data:
                break
            writer.write(data)
            await writer.drain()
    except Exception:
        pass
    finally:
        try:
            if writer.can_write_eof():
                writer.write_eof()
        except Exception:
            pass


def _configure_socket(writer: asyncio.StreamWriter) -> None:
    sock = writer.get_extra_info("socket")
    if sock is None:
        return
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        for opt_name, val in (("TCP_KEEPALIVE", 30), ("TCP_KEEPIDLE", 30), ("TCP_KEEPINTVL", 10), ("TCP_KEEPCNT", 3)):
            opt = getattr(socket, opt_name, None)
            if opt is not None:
                try:
                    sock.setsockopt(socket.IPPROTO_TCP, opt, val)
                except OSError:
                    pass
    except OSError:
        pass


async def _close_writer(writer: asyncio.StreamWriter) -> None:
    try:
        if not writer.is_closing():
            writer.close()
        await asyncio.wait_for(writer.wait_closed(), timeout=2.0)
    except Exception:
        pass


async def _handle(local_r: asyncio.StreamReader, local_w: asyncio.StreamWriter, remote_port: int) -> None:
    _configure_socket(local_w)
    remote_w: asyncio.StreamWriter | None = None
    try:
        try:
            remote_r, remote_w = await asyncio.wait_for(
                asyncio.open_connection(REMOTE_HOST, remote_port), timeout=5.0
            )
        except Exception as exc:
            print(f"[bridge] connect {REMOTE_HOST}:{remote_port} failed: {exc}", file=sys.stderr, flush=True)
            return
        _configure_socket(remote_w)
        await asyncio.gather(_pipe(local_r, remote_w), _pipe(remote_r, local_w))
    finally:
        await _close_writer(local_w)
        if remote_w is not None:
            await _close_writer(remote_w)


async def _serve_port(port: int) -> None:
    srv = await asyncio.start_server(
        lambda r, w: _handle(r, w, port), LOCAL_HOST, port, reuse_address=True
    )
    print(f"Forwarding http://{LOCAL_HOST}:{port} -> {REMOTE_HOST}:{port}", flush=True)
    async with srv:
        await srv.serve_forever()


async def main() -> None:
    await asyncio.gather(*(_serve_port(port) for port in FORWARD_PORTS))


if __name__ == "__main__":
    asyncio.run(main())
