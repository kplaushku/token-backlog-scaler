import argparse
import asyncio
import logging
import signal
from concurrent.futures import ThreadPoolExecutor

import grpc

from token_backlog_scaler.externalscaler_pb2_grpc import add_ExternalScalerServicer_to_server
from token_backlog_scaler.scaler import Scaler


async def serve(port: int) -> None:
    loop = asyncio.get_running_loop()
    loop.set_default_executor(ThreadPoolExecutor(64))
    server = grpc.aio.server()
    add_ExternalScalerServicer_to_server(Scaler(), server)
    server.add_insecure_port(f"[::]:{port}")
    await server.start()
    logging.info("listening on port %d", port)
    stop = asyncio.Event()
    for signal_ in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signal_, stop.set)
    await stop.wait()
    await server.stop(grace=3)


def main() -> None:
    parser = argparse.ArgumentParser(prog="token-backlog-scaler", description="KEDA external scaler for vLLM")
    parser.add_argument("--port", type=int, default=6000, help="port of the gRPC service (default: 6000)")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    asyncio.run(serve(arguments.port))


if __name__ == "__main__":
    main()
