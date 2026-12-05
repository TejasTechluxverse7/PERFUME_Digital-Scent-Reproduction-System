/*
 * Digital Scent Reproduction System - 3-Axis Syringe Gantry Firmware
 * Target MCU: Arduino Mega 2560 / Uno / ESP32 (with AccelStepper)
 *
 * Protocol (106-byte binary frame, little-endian):
 *   [0..1]   Magic header: 0xAA, 0x55
 *   [2]      Version:      0x01
 *   [3]      Count:        25 (NUM_CARTRIDGES)
 *   [4..103] Payload:      25 x IEEE-754 float32 volumes in mL
 *   [104..105] CRC-16/CCITT-FALSE over bytes [2..103]
 *
 * Also supports newline ASCII debug commands: PING, HOME, STATUS
 */

#include <AccelStepper.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

// ---------------------------------------------------------------------------
// Hardware Pin Assignments & Mechanical Constants
// ---------------------------------------------------------------------------
static const uint8_t NUM_CARTRIDGES = 25;
static const uint8_t PACKET_MAGIC_0 = 0xAA;
static const uint8_t PACKET_MAGIC_1 = 0x55;
static const uint8_t PACKET_VERSION = 0x01;
static const size_t PAYLOAD_BYTES = NUM_CARTRIDGES * sizeof(float);
static const size_t FRAME_BODY_BYTES = 2 + PAYLOAD_BYTES; // version + count + floats

static const uint8_t GANTRY_STEP_PIN = 2;
static const uint8_t GANTRY_DIR_PIN = 5;
static const uint8_t SYRINGE_Z_STEP_PIN = 3;
static const uint8_t SYRINGE_Z_DIR_PIN = 6;
static const uint8_t PLUNGER_STEP_PIN = 4;
static const uint8_t PLUNGER_DIR_PIN = 7;

// Set to true once normally-open home limit switches (wired to GND) are mounted.
#define USE_LIMIT_SWITCHES false

static const uint8_t LIMIT_X_HOME_PIN = 9;
static const uint8_t LIMIT_Z_HOME_PIN = 10;
static const uint8_t WASH_STATION_PUMP_PIN = 11;
static const uint8_t MIXING_FAN_PWM_PIN = 12;

static const float STEPS_PER_ML = 200.0f;
static const float MAX_SYRINGE_ML = 5.0f;
static const float MIN_DOSE_ML = 0.05f;

static const long BEAKER_POSITION_STEPS = 0;
static const long WASH_STATION_X_STEPS = 100;
static const long Z_TRAVEL_UP_STEPS = 0;
static const long Z_DIP_BOTTLE_STEPS = 800;
static const long Z_DIP_BEAKER_STEPS = 600;
static const long MAX_HOME_SEEK_STEPS = 5000;

// 25 bottle X-coordinates matching HardwareConfig (offset=200, pitch=160 steps)
static const long BOTTLE_POSITIONS[NUM_CARTRIDGES] = {
    200,  360,  520,  680,  840,
    1000, 1160, 1320, 1480, 1640,
    1800, 1960, 2120, 2280, 2440,
    2600, 2760, 2920, 3080, 3240,
    3400, 3560, 3720, 3880, 4040
};

AccelStepper gantryMotor(AccelStepper::DRIVER, GANTRY_STEP_PIN, GANTRY_DIR_PIN);
AccelStepper syringeZMotor(AccelStepper::DRIVER, SYRINGE_Z_STEP_PIN, SYRINGE_Z_DIR_PIN);
AccelStepper plungerMotor(AccelStepper::DRIVER, PLUNGER_STEP_PIN, PLUNGER_DIR_PIN);

float volumes[NUM_CARTRIDGES];
uint8_t frameBuffer[FRAME_BODY_BYTES + 2];

// ---------------------------------------------------------------------------
// Utility & Safety Functions
// ---------------------------------------------------------------------------
uint16_t crc16Ccitt(const uint8_t* data, size_t len) {
    uint16_t crc = 0xFFFF;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint16_t>(data[i]) << 8;
        for (uint8_t bit = 0; bit < 8; ++bit) {
            if (crc & 0x8000) {
                crc = (crc << 1) ^ 0x1021;
            } else {
                crc <<= 1;
            }
        }
    }
    return crc;
}

void descendNozzle(long targetZSteps) {
    syringeZMotor.moveTo(targetZSteps);
    syringeZMotor.runToPosition();
}

void ascendNozzle() {
    syringeZMotor.moveTo(Z_TRAVEL_UP_STEPS);
    syringeZMotor.runToPosition();
}

bool seekHomeLimit(AccelStepper& motor, uint8_t limitPin, long maxSteps) {
    motor.setSpeed(-300.0f);
    long stepsMoved = 0;
    while (digitalRead(limitPin) == HIGH && stepsMoved < maxSteps) {
        if (motor.runSpeed()) {
            ++stepsMoved;
        }
    }
    motor.stop();
    if (digitalRead(limitPin) == LOW) {
        motor.setCurrentPosition(0);
        return true;
    }
    return false;
}

void homeAxes() {
    if (USE_LIMIT_SWITCHES) {
        seekHomeLimit(syringeZMotor, LIMIT_Z_HOME_PIN, MAX_HOME_SEEK_STEPS);
        seekHomeLimit(gantryMotor, LIMIT_X_HOME_PIN, MAX_HOME_SEEK_STEPS);
    } else {
        ascendNozzle();
        gantryMotor.moveTo(BEAKER_POSITION_STEPS);
        gantryMotor.runToPosition();
    }
    plungerMotor.moveTo(0);
    plungerMotor.runToPosition();
}

void performClean() {
    ascendNozzle();
    gantryMotor.moveTo(WASH_STATION_X_STEPS);
    gantryMotor.runToPosition();
    descendNozzle(Z_DIP_BEAKER_STEPS);
    digitalWrite(WASH_STATION_PUMP_PIN, HIGH);
    delay(400);
    digitalWrite(WASH_STATION_PUMP_PIN, LOW);
    plungerMotor.moveTo(0);
    plungerMotor.runToPosition();
    ascendNozzle();
}

bool validateRecipeVolumes() {
    for (uint8_t i = 0; i < NUM_CARTRIDGES; ++i) {
        if (isnan(volumes[i]) || isinf(volumes[i]) || volumes[i] < 0.0f || volumes[i] > MAX_SYRINGE_ML) {
            return false;
        }
    }
    return true;
}

void dispenseFragrance() {
    ascendNozzle();
    for (uint8_t i = 0; i < NUM_CARTRIDGES; ++i) {
        if (volumes[i] < MIN_DOSE_ML) {
            continue;
        }

        // 1. Position carriage above target cartridge bottle
        gantryMotor.moveTo(BOTTLE_POSITIONS[i]);
        gantryMotor.runToPosition();

        // 2. Lower nozzle and aspirate calibrated liquid volume
        long stepsToDraw = lroundf(volumes[i] * STEPS_PER_ML);
        descendNozzle(Z_DIP_BOTTLE_STEPS);
        plungerMotor.move(stepsToDraw);
        plungerMotor.runToPosition();
        ascendNozzle();

        // 3. Move to central mixing beaker and dispense
        gantryMotor.moveTo(BEAKER_POSITION_STEPS);
        gantryMotor.runToPosition();
        descendNozzle(Z_DIP_BEAKER_STEPS);
        plungerMotor.move(-stepsToDraw);
        plungerMotor.runToPosition();
        ascendNozzle();

        // 4. Purge / rinse syringe between ingredients
        performClean();
    }

    // Activate mixing chamber fan briefly to homogenize headspace
    analogWrite(MIXING_FAN_PWM_PIN, 200);
    delay(1000);
    analogWrite(MIXING_FAN_PWM_PIN, 0);
}

void handleAsciiCommand(char firstChar) {
    char cmdBuf[32];
    cmdBuf[0] = firstChar;
    size_t idx = 1;
    unsigned long startMs = millis();
    while (idx < sizeof(cmdBuf) - 1 && (millis() - startMs) < 50) {
        if (Serial.available()) {
            char ch = static_cast<char>(Serial.read());
            if (ch == '\n' || ch == '\r') {
                break;
            }
            cmdBuf[idx++] = ch;
        }
    }
    cmdBuf[idx] = '\0';

    if (strcmp(cmdBuf, "PING") == 0) {
        Serial.println("PONG");
    } else if (strcmp(cmdBuf, "HOME") == 0) {
        homeAxes();
        Serial.println("OK:HOMED");
    } else if (strcmp(cmdBuf, "STATUS") == 0) {
        Serial.println("OK:READY");
    } else {
        Serial.println("ERR:UNKNOWN_CMD");
    }
}

void setup() {
    Serial.begin(115200);
    Serial.setTimeout(500);

    pinMode(LIMIT_X_HOME_PIN, INPUT_PULLUP);
    pinMode(LIMIT_Z_HOME_PIN, INPUT_PULLUP);
    pinMode(WASH_STATION_PUMP_PIN, OUTPUT);
    pinMode(MIXING_FAN_PWM_PIN, OUTPUT);
    digitalWrite(WASH_STATION_PUMP_PIN, LOW);
    analogWrite(MIXING_FAN_PWM_PIN, 0);

    gantryMotor.setMaxSpeed(1200.0f);
    gantryMotor.setAcceleration(600.0f);

    syringeZMotor.setMaxSpeed(800.0f);
    syringeZMotor.setAcceleration(400.0f);

    plungerMotor.setMaxSpeed(600.0f);
    plungerMotor.setAcceleration(300.0f);

    homeAxes();
    Serial.println("OK:READY");
}

void loop() {
    if (!Serial.available()) {
        return;
    }

    int firstByte = Serial.read();
    if (firstByte < 0) {
        return;
    }

    if (static_cast<uint8_t>(firstByte) != PACKET_MAGIC_0) {
        if (firstByte >= 'A' && firstByte <= 'Z') {
            handleAsciiCommand(static_cast<char>(firstByte));
        }
        return;
    }

    // Wait briefly for second magic byte
    unsigned long startMs = millis();
    while (!Serial.available() && (millis() - startMs) < 100) {
        // spin briefly for second magic byte
    }
    if (!Serial.available() || static_cast<uint8_t>(Serial.read()) != PACKET_MAGIC_1) {
        Serial.println("ERR:BAD_MAGIC");
        return;
    }

    size_t expectedRemaining = FRAME_BODY_BYTES + 2;
    size_t bytesRead = Serial.readBytes(reinterpret_cast<char*>(frameBuffer), expectedRemaining);
    if (bytesRead != expectedRemaining) {
        Serial.println("ERR:TIMEOUT");
        return;
    }

    uint8_t version = frameBuffer[0];
    uint8_t count = frameBuffer[1];
    if (version != PACKET_VERSION || count != NUM_CARTRIDGES) {
        Serial.println("ERR:HEADER_MISMATCH");
        return;
    }

    uint16_t receivedCrc = static_cast<uint16_t>(frameBuffer[FRAME_BODY_BYTES]) |
                           (static_cast<uint16_t>(frameBuffer[FRAME_BODY_BYTES + 1]) << 8);
    uint16_t computedCrc = crc16Ccitt(frameBuffer, FRAME_BODY_BYTES);
    if (receivedCrc != computedCrc) {
        Serial.println("ERR:CRC_MISMATCH");
        return;
    }

    memcpy(volumes, &frameBuffer[2], PAYLOAD_BYTES);
    if (!validateRecipeVolumes()) {
        Serial.println("ERR:OUT_OF_RANGE");
        return;
    }

    dispenseFragrance();
    Serial.println("OK:DISPENSED");
}
