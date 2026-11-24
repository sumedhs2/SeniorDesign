"""Decode a version 1 EmotiBit BLE sensor notification."""

import argparse
import json
import math
import struct


CHANNELS = {1: "PG", 2: "AX", 3: "AY", 4: "AZ"}
SAMPLE_INTERVAL_MS = 40


def decode(packet):
    if len(packet) < 8:
        raise ValueError("Truncated notification header")
    channel, count, sequence, start = struct.unpack_from("<BBHI", packet)
    if channel not in CHANNELS or not 1 <= count <= 3 or len(packet) != 8 + 4 * count:
        raise ValueError("Invalid channel, sample count, or length")
    values = struct.unpack_from(f"<{count}f", packet, 8)
    if not all(map(math.isfinite, values)):
        raise ValueError("Nonfinite sensor values")
    return {
        "channel": CHANNELS[channel],
        "sequence": sequence,
        "timestamps_ms": [
            (start + i * SAMPLE_INTERVAL_MS) & 0xFFFFFFFF for i in range(count)
        ],
        "values": values,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notification_hex")
    args = parser.parse_args()
    print(json.dumps(decode(bytes.fromhex(args.notification_hex))))
