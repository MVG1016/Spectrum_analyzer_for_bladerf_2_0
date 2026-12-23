#include "Transmitter.h"
#include <chrono>
#include <cmath>

bool runTransmit(BladeRfDevice& device, const TxSettings& s,
                 const std::atomic<bool>& cancel, const ScanReport& report) {
    // Постоянные I/Q дают несущую точно на частоте гетеродина (70% шкалы ЦАП)
    std::vector<int16_t> iq(8192 * 2, 0);
    for (size_t k = 0; k < iq.size(); k += 2) iq[k] = 1433;

    const long long steps = s.sweep
        ? static_cast<long long>((s.stopMHz - s.startMHz) / s.stepMHz + 1e-6) : 0;
    bool ok = true;
    do {
        for (long long k = 0; ok && k <= steps && !cancel; ++k) {
            const double mhz = s.startMHz + k * s.stepMHz;
            const int gain = steps == 0 ? s.startGain : static_cast<int>(std::lround(
                s.startGain + (s.stopGain - s.startGain) * static_cast<double>(k) / steps));
            ok = device.setTx(static_cast<uint64_t>(std::llround(mhz * 1e6)), gain);
            if (!ok) break;
            report(L"TX: " + std::to_wstring(mhz) + L" МГц, усиление "
                   + std::to_wstring(gain) + L" дБ");
            const auto until = std::chrono::steady_clock::now()
                               + std::chrono::milliseconds(s.dwellMs);
            do { ok = device.send(iq); }
            while (ok && !cancel && (!s.sweep || std::chrono::steady_clock::now() < until));
        }
    } while (ok && s.sweep && !cancel);
    device.stopTx();
    return ok;
}
