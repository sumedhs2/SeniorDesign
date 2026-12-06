#include <Arduino.h>
#include <BLE2902.h>
#include <BLEDevice.h>
#include <cstring>
#include "EmotiBit.h"

#ifndef EMOTIBIT_BLE_TRANSPORT
#error Set EMOTIBIT_BLE_TRANSPORT for the entire firmware build.
#endif

namespace {
constexpr char SERVICE_UUID[] = "eb570001-5c11-4daa-9c3a-649c5d00b342";
constexpr char DATA_UUID[] = "eb570002-5c11-4daa-9c3a-649c5d00b342";
constexpr size_t SAMPLES_PER_PACKET = 3;
constexpr uint32_t SAMPLE_INTERVAL_MS = 40;

struct Channel {
  EmotiBit::DataType type;
  uint8_t id;
  uint16_t sequence;
};

EmotiBit emotibit;
BLEServer* server;
BLECharacteristic* sensorData;
BLE2902* subscription;
Channel channels[] = {
  {EmotiBit::DataType::PPG_GREEN, 1, 0},
  {EmotiBit::DataType::ACCELEROMETER_X, 2, 0},
  {EmotiBit::DataType::ACCELEROMETER_Y, 3, 0},
  {EmotiBit::DataType::ACCELEROMETER_Z, 4, 0},
};

class ConnectionCallbacks : public BLEServerCallbacks {
  void onDisconnect(BLEServer*) override {
    BLEDevice::startAdvertising();
  }
};

ConnectionCallbacks callbacks;

void sendChannel(Channel& channel) {
  uint32_t newest = 0;
  float* values = nullptr;
  const size_t count = emotibit.readData(channel.type, &values, newest);
  for (size_t offset = 0; offset < count; offset += SAMPLES_PER_PACKET) {
    const size_t remaining = count - offset;
    const size_t length = min(remaining, SAMPLES_PER_PACKET);
    const uint32_t start = newest - (count - 1 - offset) * SAMPLE_INTERVAL_MS;
    const uint16_t seq = channel.sequence++;
    if (server->getConnectedCount() == 0 || !subscription->getNotifications()) {
      continue;
    }
    // ESP32 uses little-endian integer and IEEE-754 float representation.
    uint8_t packet[20];
    packet[0] = channel.id;
    packet[1] = static_cast<uint8_t>(length);
    memcpy(packet + 2, &seq, sizeof(seq));
    memcpy(packet + 4, &start, sizeof(start));
    memcpy(packet + 8, values + offset, length * sizeof(float));
    sensorData->setValue(packet, 8 + length * sizeof(float));
    sensorData->notify();
  }
}
}

void setup() {
  Serial.begin(115200);
  emotibit.setup("EmotiBit_BLE");
  BLEDevice::init("EmotiBit BLE");
  server = BLEDevice::createServer();
  server->setCallbacks(&callbacks);
  BLEService* service = server->createService(SERVICE_UUID);
  sensorData = service->createCharacteristic(DATA_UUID, BLECharacteristic::PROPERTY_NOTIFY);
  subscription = new BLE2902();
  sensorData->addDescriptor(subscription);
  service->start();
  BLEAdvertising* advertising = BLEDevice::getAdvertising();
  advertising->addServiceUUID(SERVICE_UUID);
  advertising->setScanResponse(true);
  advertising->start();
}

void loop() {
  emotibit.update();
  for (auto& channel : channels) {
    sendChannel(channel);
  }
  delay(1);
}
