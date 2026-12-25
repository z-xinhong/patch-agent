"""Run under python3 -I inside the networkless worker container."""

import asyncio
import sys
from pathlib import Path


async def copy_stream(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    while chunk := await reader.read(65536):
        writer.write(chunk)
        await writer.drain()


async def relay(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        incoming, outgoing = await asyncio.open_unix_connection(sys.argv[1])
        try:
            streams = [
                asyncio.create_task(copy_stream(reader, outgoing)),
                asyncio.create_task(copy_stream(incoming, writer)),
            ]
            _, pending = await asyncio.wait(streams, return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                task.cancel()
            for result in await asyncio.gather(*streams, return_exceptions=True):
                if isinstance(result, Exception) and not isinstance(result, ConnectionError):
                    raise result
        finally:
            outgoing.close()
    finally:
        writer.close()


async def main() -> None:
    server = await asyncio.start_server(relay, "127.0.0.1", int(sys.argv[2]))
    async with server:
        if sys.argv[2] == "18080":
            Path("/tmp/.mini-egress-ready").touch()
        print(server.sockets[0].getsockname()[1], flush=True)
        await asyncio.sleep(int(sys.argv[3]))


if __name__ == "__main__":
    asyncio.run(main())
