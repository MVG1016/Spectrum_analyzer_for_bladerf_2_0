#pragma once
#include "BladeRfDevice.h"
#include <atomic>

enum AudioMode { WFM, NFM, AM, USB, LSB };  // порядок как в списке окна

struct FmControls {                       // меняются из окна во время приёма
    std::atomic<double> mhz{100.0};
    std::atomic<int> mode{WFM};
    std::atomic<int> volume{50};          // 0..100
};

// Приём широкополосного FM (моно) с выводом в динамики
bool runFm(BladeRfDevice& device, int gainDb, const FmControls& controls,
           const std::atomic<bool>& cancel);
