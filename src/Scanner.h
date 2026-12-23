#pragma once
#include "BladeRfDevice.h"
#include <atomic>
#include <filesystem>
#include <functional>

struct ScanSettings {
    double startMHz;
    double stopMHz;
    double stepMHz;
};

using ScanReport = std::function<void(const std::wstring&)>;

// Проходит диапазон и пишет уровень сигнала на каждой частоте в CSV.
// Не зависит от GUI: сообщения отдаются через report.
bool runScan(BladeRfDevice& device, const ScanSettings& s,
             const std::filesystem::path& logDir,
             const std::atomic<bool>& cancel, const ScanReport& report);

std::wstring widen(const std::string& text);
