#pragma once
#include "BladeRfDevice.h"
#include <atomic>
#include <functional>

inline std::atomic<bool> g_smooth{true};  // «Сглаживание спектра», переключается из окна

struct SpectrumFrame {
    double startMHz = 0, stopMHz = 0;
    double sweepMs = 0;      // длительность последнего полного прохода
    std::vector<float> db;
    bool complete = false;    // проход закончен: пора добавить строку водопада  // от нижней частоты к верхней
};

// Приём в цикле до cancel; кадры отдаются около 20 раз в секунду
bool runSpectrum(BladeRfDevice& device, double startMHz, double stopMHz, int gainDb, const std::atomic<bool>& cancel,
                 const std::function<void(const SpectrumFrame&)>& onFrame);
