#include "Recorder.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <mutex>
#include <thread>

bool runRecord(BladeRfDevice& device, const RecordSettings& s, const std::filesystem::path& dir,
               const std::atomic<bool>& cancel, const ScanReport& report) {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    const auto stamp = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    const auto path = dir / ("iq_" + std::to_string(stamp) + "_" + std::to_string(
        std::llround(s.centerMHz * 1000)) + "kHz.sc16q11");
    std::ofstream file(path, std::ios::binary);
    if (!file) { report(L"Ошибка: не удалось создать файл записи"); return false; }

    const auto rate = static_cast<uint32_t>(std::llround(s.rateMsps * 1e6));
    device.setQuickTune(false);
    if (!device.startRx(rate, static_cast<uint32_t>(rate * 0.8), s.gainDb, true) ||
        !device.tune(static_cast<uint64_t>(std::llround(s.centerMHz * 1e6))))
        return false;

    // Запись на диск в отдельном потоке, чтобы не задерживать приём
    std::deque<std::vector<int16_t>> queue;
    std::mutex mutex;
    std::condition_variable ready;
    bool done = false, diskError = false;
    std::thread writer([&] {
        std::unique_lock<std::mutex> lock(mutex);
        while (true) {
            ready.wait(lock, [&] { return done || !queue.empty(); });
            if (queue.empty()) break;
            auto block = std::move(queue.front());
            queue.pop_front();
            lock.unlock();
            file.write(reinterpret_cast<const char*>(block.data()), block.size() * sizeof(int16_t));
            lock.lock();
            if (!file) diskError = true;
        }
    });

    const auto total = static_cast<uint64_t>(s.seconds * rate);
    uint64_t written = 0;
    unsigned overruns = 0;
    int skip = 10;  // переходный процесс после настройки
    bool ok = true;
    report(L"Запись началась...");
    while (ok && !cancel && written < total) {
        std::vector<int16_t> block(16384 * 2);
        unsigned count = 0;
        bool overrun = false;
        ok = device.readMeta(block, count, overrun);
        if (!ok || skip-- > 0) continue;
        if (overrun) ++overruns;
        const auto take = static_cast<size_t>(std::min<uint64_t>(count, total - written));
        block.resize(take * 2);
        written += take;
        std::lock_guard<std::mutex> lock(mutex);
        if (diskError || queue.size() > 2000) {
            report(L"Ошибка: диск не успевает или переполнен");
            ok = false;
        }
        queue.push_back(std::move(block));
        ready.notify_one();
    }
    device.stopRx();
    { std::lock_guard<std::mutex> lock(mutex); done = true; }
    ready.notify_one();
    writer.join();

    auto info = path;
    info.replace_extension(".txt");
    std::ofstream(info) << "format=sc16q11\nfrequency_Hz=" << std::llround(s.centerMHz * 1e6)
                        << "\nsample_rate=" << rate << "\ngain_dB=" << s.gainDb
                        << "\nsamples=" << written << "\noverruns=" << overruns << '\n';
    report(L"Записано отсчётов: " + std::to_wstring(written) +
           L", потерь (overrun): " + std::to_wstring(overruns));
    report(L"Файл: " + path.wstring());
    return ok && !diskError;
}
