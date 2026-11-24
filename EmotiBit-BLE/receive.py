"""Capture or simulate EmotiBit BLE notifications as JSON lines."""

import argparse
import asyncio
import json
import struct

from decode import decode


SERVICE_UUID = "eb570001-5c11-4daa-9c3a-649c5d00b342"
DATA_UUID = "eb570002-5c11-4daa-9c3a-649c5d00b342"


class Receiver:
    def __init__(self):
        self.last_sequence = {}

    def accept(self, packet):
        try:
            message = decode(packet)
        except ValueError as error:
            return {"status": "invalid", "error": str(error)}
        channel = message["channel"]
        seq = message["sequence"]
        previous = self.last_sequence.get(channel)
        if previous is not None:
            step = (seq - previous) & 0xFFFF
            if step == 0 or step >= 0x8000:
                return {"status": "stale", **message}
            message["missing_packets"] = step - 1
        self.last_sequence[channel] = seq
        return {"status": "ok", **message}


def emit(receiver, packet):
    print(json.dumps(receiver.accept(packet)), flush=True)


def simulate():
    receiver = Receiver()
    for seq, start in ((65535, 40), (0, 160), (2, 400)):
        for channel in range(1, 5):
            emit(receiver, struct.pack("<BBHIfff", channel, 3, seq, start, 1, 2, 3))
    emit(receiver, b"\x01")


async def capture(seconds):
    try:
        from bleak import BleakClient, BleakScanner
    except ImportError as error:
        raise SystemExit("Install bleak to use live BLE capture.") from error
    device = await BleakScanner.find_device_by_filter(
        lambda _, advertisement: SERVICE_UUID in advertisement.service_uuids,
        timeout=15,
    )
    if device is None:
        raise SystemExit("No nearby device advertised the EmotiBit BLE service.")
    receiver = Receiver()
    async with BleakClient(device) as client:
        await client.start_notify(DATA_UUID, lambda _, packet: emit(receiver, packet))
        await asyncio.sleep(seconds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--seconds", type=int, default=30)
    args = parser.parse_args()
    if args.simulate:
        simulate()
    elif args.seconds > 0:
        asyncio.run(capture(args.seconds))
    else:
        parser.error("--seconds must be positive")
