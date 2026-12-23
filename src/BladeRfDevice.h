#pragma once
#include <libbladeRF.h>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <map>
#include <string>
#include <vector>

// Обёртка над libbladeRF. Методы возвращают false, текст ошибки в lastError().
class BladeRfDevice {
public:
    BladeRfDevice() = default;
    ~BladeRfDevice() { close(); }
    BladeRfDevice(const BladeRfDevice&) = delete;
    BladeRfDevice& operator=(const BladeRfDevice&) = delete;

    bool open();
    void close();
    bool isOpen() const { return dev_ != nullptr; }

    void setChannel(int index) { rx_ = BLADERF_CHANNEL_RX(index); }  // 0 = RX1, 1 = RX2
    void setQuickTune(bool on) { quick_ = on; }
    bool startRx(uint32_t sampleRate, uint32_t bandwidth, int gainDb, bool meta = false);
    void stopRx();
    // Перестройка частоты, сброс старых данных и чтение свежего блока I/Q
    bool capture(uint64_t freqHz, std::vector<int16_t>& iq);

    bool tune(uint64_t freqHz);
    bool read(std::vector<int16_t>& iq);

    bool readMeta(std::vector<int16_t>& iq, unsigned& count, bool& overrun);

    bool startTx(int channel);
    bool setTx(uint64_t freqHz, int gainDb);
    bool send(const std::vector<int16_t>& iq);
    void stopTx();

    const std::string& lastError() const { return error_; }
    const std::string& txError() const { return txError_; }
    bool txActive() const { return txActive_; }

private:
    bool check(int status, const char* what);
    bladerf* dev_ = nullptr;
    bladerf_channel tx_ = BLADERF_CHANNEL_TX(0);
    bool quick_ = true;
    std::map<uint64_t, bladerf_quick_tune> profiles_;  // сохранённые настройки частот
    bladerf_channel rx_ = BLADERF_CHANNEL_RX(0);
    bool checkTx(int status, const char* what);
    std::string error_, txError_;   // раздельно: приём и передача в разных потоках
    std::mutex setup_;              // настройка потоков по очереди
    std::atomic<bool> txActive_{false};
};
