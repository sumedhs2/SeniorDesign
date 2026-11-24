# EmotiBit BLE workspace

This workspace contains a bench prototype for the Adafruit HUZZAH32 Feather ESP32.
The [upstream commit](UPSTREAM_COMMIT) identifies the EmotiBit firmware snapshot.
The BLE build flag selects a GATT transport while retaining EmotiBit sensor
initialization and sampling. It bypasses Wi-Fi setup and credentials. Keep the
SD card installed for firmware initialization.

The Feather M0 WiFi needs a separate BLE bridge or a compatible replacement
Feather. Confirm the label on the Feather underneath the sensor board before
choosing a build target.

## Build

With bash, Git, jq, and PlatformIO installed, from this workspace:

```sh
bash firmware/download_dependencies.sh
pio run -d firmware/EmotiBit_ble_firmware -e featheresp32_ble
```

The build target uses the same ESP32 platform version as the bundled upstream
firmware. The ESP32 Arduino core provides the BLE library. Avoid the alternate
100 Hz PPG firmware with this packet format.
This build uses the ESP32 `min_spiffs.csv` layout to fit the application on
the board's 4 MB flash. Use the PlatformIO upload target when bench flashing so
the application and its partition table are flashed together.

On the Windows machine with the local `.toolchain` directory installed, run
`powershell -NoProfile -File .\build-local.ps1` from this workspace. The script
temporarily uses an unused drive letter to keep compiler paths short. Pass
`-Drive S:` if R: is occupied.

## Receive data

The phone acts as the BLE central. Scan for service
`eb570001-5c11-4daa-9c3a-649c5d00b342` and subscribe to characteristic
`eb570002-5c11-4daa-9c3a-649c5d00b342`. Each little-endian notification
is 12, 16, or 20 bytes:

| Offset | Field |
| --- | --- |
| 0 | Channel ID. 1 green PPG, 2 acceleration X, 3 Y, 4 Z |
| 1 | Number of samples, from 1 to 3 |
| 2 | Unsigned 16-bit per-channel sequence number |
| 4 | Unsigned 32-bit approximate first sample time in device milliseconds |
| 8 | One to three float32 values |

Within a packet, nominal sample spacing is 40 ms. The packetizer estimates time
from the SDK buffer timestamp. Verify timing on the board before using these
timestamps for multi-channel alignment. Reset receiver state on reconnect and
detect per-channel sequence gaps. Build complete, aligned 30-second windows for
the existing model and skip gaps.

```sh
python decode.py 01020100e80300000000a03f00002040
python receive.py --simulate
```

`receive.py` outputs one JSON line per notification and reports sequence gaps
per channel. To capture live, install Bleak in the Python environment running
the receiver and use `python receive.py --seconds 60`. Restart capture after a
disconnect to start a fresh sequence history.

## Bench validation

The next hardware check is to boot with Wi-Fi unavailable, subscribe from a
phone, count notifications per channel, check timestamp and sequence gaps, and
reconnect. Check that the phone can also maintain the separate vest connection.
This bench implementation has no authentication or encryption configured. Use
test signals for wireless checks and add authenticated access before collecting
wearer physiology.
