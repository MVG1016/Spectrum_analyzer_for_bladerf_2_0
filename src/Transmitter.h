#pragma once
#include "Scanner.h"

struct TxSettings {
    int channel;                 // 0 = TX1, 1 = TX2
    bool sweep;
    double startMHz, stopMHz, stepMHz;
    int startGain, stopGain, dwellMs;
};

// Передаёт несущую (одна частота или свип по кругу), пока не установлен cancel
bool runTransmit(BladeRfDevice& device, const TxSettings& s,
                 const std::atomic<bool>& cancel, const ScanReport& report);
