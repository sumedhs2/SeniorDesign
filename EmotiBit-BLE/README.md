# EmotiBit BLE firmware

This bench build streams green PPG and three-axis acceleration from an EmotiBit attached to an Adafruit HUZZAH32 Feather. It retains the upstream sensor initialization and sampling, then delivers measurements through a BLE GATT characteristic. The [upstream revision](UPSTREAM_COMMIT) and [firmware license](firmware/LICENSE) identify the starting point.

## Build for the ESP32 Feather

Install Bash, Git, jq, and PlatformIO. From this directory:

```sh
bash firmware/download_dependencies.sh
pio run -d firmware/EmotiBit_ble_firmware -e featheresp32_ble
```

Keep the SD card installed for sensor initialization. The ESP32 build uses the `min_spiffs.csv` partition layout on 4 MB flash. Use PlatformIO's upload target when flashing the application and partition table together. Check the Feather model first because the M0 WiFi requires a separate BLE bridge.

## Notification format

The receiver scans for service `eb570001-5c11-4daa-9c3a-649c5d00b342` and subscribes to characteristic `eb570002-5c11-4daa-9c3a-649c5d00b342`. Each notification is 12, 16, or 20 bytes, in little-endian order.

| Offset | Field |
| ---: | --- |
| 0 | Channel ID. 1 is green PPG, then 2 through 4 are acceleration X, Y, and Z. |
| 1 | Sample count, from 1 to 3 |
| 2 | Unsigned 16-bit sequence number for that channel |
| 4 | Unsigned 32-bit approximate device time of the first sample in milliseconds |
| 8 | One to three float32 sensor values |

Samples within a packet are nominally 40 ms apart. The packetizer estimates timing from the sensor buffer timestamp. The receiver detects sequence gaps per channel and starts a fresh sequence history on reconnect.

## Bench check

```sh
python decode.py 01020100e80300000000a03f00002040
python receive.py --simulate
```

For live capture, install Bleak and run `python receive.py --seconds 60`. The receiver emits one JSON line per notification. This firmware is a bench transport prototype. Live testing should use test signals until the connection has authenticated access and the timing and reconnect behavior have been verified.
