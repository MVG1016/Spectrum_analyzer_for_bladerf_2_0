#pragma once
#include "Scanner.h"

struct RecordSettings {
    double centerMHz, rateMsps, seconds;
    int gainDb;
};

// Пишет сырые отсчёты SC16 Q11 (I, Q по int16) и текстовый файл с параметрами
bool runRecord(BladeRfDevice& device, const RecordSettings& s, const std::filesystem::path& dir,
               const std::atomic<bool>& cancel, const ScanReport& report);
