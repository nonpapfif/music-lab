"""Read bounded VST broker responses through inherited anonymous pipes."""

import base64
import json
import os

import numpy as np


class Broker:
    def __init__(self, write_fd, read_fd):
        self.requests = os.fdopen(write_fd, "wb")
        self.replies = os.fdopen(read_fd, "rb")
        self.info = self.receive()
        if not self.info["ready"] or self.info["vendor_probes_denied"] != 3:
            raise RuntimeError("The VST broker did not pass its isolation preflight")

    def receive(self):
        reply = self.replies.readline(1000000)
        if not reply or not reply.endswith(b"\n"):
            raise RuntimeError("The isolated VST broker closed its pipe or exceeded the bound")
        return json.loads(reply)

    def request(self, mode, vector=None):
        parameters = None if vector is None else vector.tolist()
        self.requests.write(json.dumps([mode, parameters], allow_nan=False).encode() + b"\n")
        self.requests.flush()
        if mode == "quit":
            return None
        return self.receive()

    @staticmethod
    def array(payload):
        return np.frombuffer(base64.b64decode(payload, validate=True), dtype=np.float32)

    def measure(self, vector):
        result = self.request("measure", vector)
        return None if result is None else self.array(result)

    def score(self, vector):
        result = self.request("score", vector)
        if result is None:
            return None, None
        return self.array(result["embedding"]), result["metric"]

    def seal(self, vector):
        raw = self.request("seal", vector)
        return base64.b64decode(raw, validate=True)
