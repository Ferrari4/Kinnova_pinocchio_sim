from pathlib import Path
import subprocess
import sys
import time

import meshcat
import zmq


def server_web_url(zmq_url, timeout_ms=300):
    context = zmq.Context()
    request = context.socket(zmq.REQ)
    request.setsockopt(zmq.LINGER, 0)

    try:
        request.connect(zmq_url)
        request.send(b"url")

        if request.poll(timeout_ms, zmq.POLLIN):
            response = request.recv().decode("utf-8")

            if response.startswith(("http://", "https://")):
                return response

        return None

    finally:
        request.close()
        context.term()


def get_meshcat_viewer():
    zmq_url = "tcp://127.0.0.1:6000"

    if server_web_url(zmq_url) is None:
        log_path = Path(__file__).resolve().parent / ".meshcat-server.log"

        # Start a server independently of the simulation process.
        with log_path.open("a") as output:
            server = subprocess.Popen(
                [
                    sys.executable, "-u", "-m",
                    "meshcat.servers.zmqserver",
                    "--zmq-url", zmq_url,
                ],
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

        deadline = time.monotonic() + 10.0

        while server_web_url(zmq_url) is None:
            if server.poll() is not None:
                raise RuntimeError(f"Meshcat server exited. See {log_path}")

            if time.monotonic() >= deadline:
                server.terminate()
                server.wait(timeout=5)
                raise RuntimeError(f"Meshcat server did not become ready. See {log_path}")

            time.sleep(0.1)

        print("Started persistent Meshcat server")

    else:
        print("Reusing existing Meshcat server")

    return meshcat.Visualizer(zmq_url=zmq_url)