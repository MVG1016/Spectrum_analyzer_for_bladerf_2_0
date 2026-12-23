#include "Scanner.h"
#include <cmath>
#include <ctime>
#include <cstdio>
#include <cwchar>
#include <fstream>

// Тексты ошибок libbladeRF состоят из ASCII
std::wstring widen(const std::string& text) { return std::wstring(text.begin(), text.end()); }

namespace {
// Средняя мощность в dBFS без постоянной составляющей (утечки гетеродина)
double powerDbfs(const std::vector<int16_t>& iq) {
    const size_t n = iq.size() / 2;
    double meanI = 0, meanQ = 0, sum = 0;
    for (size_t k = 0; k < n; ++k) { meanI += iq[2 * k]; meanQ += iq[2 * k + 1]; }
    meanI /= n;
    meanQ /= n;
    for (size_t k = 0; k < n; ++k) {
        const double i = iq[2 * k] - meanI, q = iq[2 * k + 1] - meanQ;
        sum += i * i + q * q;
    }
    return 10.0 * std::log10(sum / n / (2048.0 * 2048.0) + 1e-12);
}

std::string timestamp(const char* format) {
    const std::time_t now = std::time(nullptr);
    char buf[32];
    std::strftime(buf, sizeof(buf), format, std::localtime(&now));
    return buf;
}
}

bool runScan(BladeRfDevice& device, const ScanSettings& s,
             const std::filesystem::path& logDir,
             const std::atomic<bool>& cancel, const ScanReport& report) {
    std::error_code ec;
    std::filesystem::create_directories(logDir, ec);
    const auto path = logDir / ("scan_" + timestamp("%Y%m%d_%H%M%S") + ".csv");
    std::ofstream log(path);
    if (!log) { report(L"Ошибка: не удалось создать лог " + path.wstring()); return false; }
    log << "time;frequency_MHz;power_dBFS\n";

    if (!device.startRx(device.txActive() ? 30720000 : 10000000, 1500000, 30)) {
        report(L"Ошибка: " + widen(device.lastError()));
        return false;
    }

    std::vector<int16_t> iq(8192 * 2);
    const long long steps = static_cast<long long>((s.stopMHz - s.startMHz) / s.stepMHz + 1e-6);
    bool ok = true;
    double bestDb = -1000, bestMHz = 0;

    for (long long k = 0; k <= steps && !cancel; ++k) {
        const double mhz = s.startMHz + k * s.stepMHz;
        if (!device.capture(static_cast<uint64_t>(std::llround(mhz * 1e6)), iq)) {
            report(L"Ошибка: " + widen(device.lastError()));
            ok = false;
            break;
        }
        const double db = powerDbfs(iq);
        if (db > bestDb) { bestDb = db; bestMHz = mhz; }
        log << timestamp("%Y-%m-%d %H:%M:%S") << ';' << mhz << ';' << db << '\n';
        log.flush();

        wchar_t line[96];
        swprintf(line, 96, L"%.3f МГц: %.1f dBFS", mhz, db);
        report(line);
    }
    device.stopRx();

    if (bestDb > -1000) {
        wchar_t line[128];
        swprintf(line, 128, L"Максимум: %.3f МГц (%.1f dBFS)", bestMHz, bestDb);
        report(line);
    }
    report(L"Лог: " + path.wstring());
    return ok;
}
