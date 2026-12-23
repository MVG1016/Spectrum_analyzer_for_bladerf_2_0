#include "BladeRfDevice.h"

namespace {
const unsigned kTimeoutMs = 3500;
const int kFlushBlocks = 20;  // больше, чем помещается в очереди потока
}

bool BladeRfDevice::check(int status, const char* what) {
    if (status == 0) return true;
    error_ = std::string(what) + ": " + bladerf_strerror(status);
    return false;
}

bool BladeRfDevice::open() {
    close();
    if (!check(bladerf_open(&dev_, nullptr), "open")) {
        dev_ = nullptr;
        return false;
    }
    if (bladerf_is_fpga_configured(dev_) <= 0) {
        error_ = "FPGA не сконфигурирована";
        close();
        return false;
    }
    return true;
}

void BladeRfDevice::close() {
    if (dev_) bladerf_close(dev_);
    dev_ = nullptr;
}

bool BladeRfDevice::startRx(uint32_t sampleRate, uint32_t bandwidth, int gainDb, bool meta) {
    if (!dev_) { error_ = "устройство не подключено"; return false; }
    std::lock_guard<std::mutex> lock(setup_);
    // переоткрываем только когда передача не идёт, иначе она оборвётся
    if (!txActive_ && !open()) return false;
    profiles_.clear();
    // Усиление фиксированное (MGC), чтобы уровни на разных частотах можно было сравнивать
    return check(bladerf_set_sample_rate(dev_, rx_, sampleRate, nullptr), "sample rate")
        && check(bladerf_set_bandwidth(dev_, rx_, bandwidth, nullptr), "bandwidth")
        && check(bladerf_set_gain_mode(dev_, rx_, BLADERF_GAIN_MGC), "gain mode")
        && check(bladerf_set_gain(dev_, rx_, gainDb), "gain")
        && check(bladerf_sync_config(dev_, BLADERF_RX_X1, meta ? BLADERF_FORMAT_SC16_Q11_META : BLADERF_FORMAT_SC16_Q11,
                                     meta ? 32 : 8, meta ? 16384 : 8192, meta ? 16 : 4, kTimeoutMs), "sync config")
        && check(bladerf_enable_module(dev_, rx_, true), "enable RX");
}

void BladeRfDevice::stopRx() {
    if (dev_) bladerf_enable_module(dev_, rx_, false);
}

bool BladeRfDevice::capture(uint64_t freqHz, std::vector<int16_t>& iq) {
    if (!tune(freqHz)) return false;
    const unsigned count = static_cast<unsigned>(iq.size() / 2);
    for (int i = 0; i <= kFlushBlocks; ++i) {
        if (!check(bladerf_sync_rx(dev_, iq.data(), count, nullptr, kTimeoutMs), "rx"))
            return false;
    }
    return true;
}

bool BladeRfDevice::tune(uint64_t freqHz) {
    const auto it = profiles_.find(freqHz);
    if (it != profiles_.end()) {
        if (bladerf_schedule_retune(dev_, rx_, BLADERF_RETUNE_NOW, freqHz, &it->second) == 0)
            return true;
        quick_ = false;  // не поддерживается: дальше обычная перестройка
        profiles_.clear();
    }
    if (!check(bladerf_set_frequency(dev_, rx_, freqHz), "frequency")) return false;
    bladerf_quick_tune q{};
    if (quick_ && profiles_.size() < 256 && bladerf_get_quick_tune(dev_, rx_, &q) == 0)
        profiles_[freqHz] = q;
    return true;
}

bool BladeRfDevice::read(std::vector<int16_t>& iq) {
    return check(bladerf_sync_rx(dev_, iq.data(), static_cast<unsigned>(iq.size() / 2),
                                 nullptr, kTimeoutMs), "rx");
}

bool BladeRfDevice::readMeta(std::vector<int16_t>& iq, unsigned& count, bool& overrun) {
    bladerf_metadata meta{};
    meta.flags = BLADERF_META_FLAG_RX_NOW;
    if (!check(bladerf_sync_rx(dev_, iq.data(), static_cast<unsigned>(iq.size() / 2),
                               &meta, kTimeoutMs), "rx"))
        return false;
    count = meta.actual_count;
    overrun = (meta.status & BLADERF_META_STATUS_OVERRUN) != 0;
    return true;
}

bool BladeRfDevice::checkTx(int status, const char* what) {
    if (status == 0) return true;
    txError_ = std::string(what) + ": " + bladerf_strerror(status);
    return false;
}

// Вызывать, когда приём остановлен. Частота дискретизации общая для RX и TX.
bool BladeRfDevice::startTx(int channel) {
    std::lock_guard<std::mutex> lock(setup_);
    if (!open()) { txError_ = error_; return false; }
    tx_ = BLADERF_CHANNEL_TX(channel);
    txActive_ = checkTx(bladerf_set_sample_rate(dev_, tx_, 30720000, nullptr), "tx sample rate")
        && checkTx(bladerf_set_bandwidth(dev_, tx_, 1500000, nullptr), "tx bandwidth")
        && checkTx(bladerf_sync_config(dev_, BLADERF_TX_X1, BLADERF_FORMAT_SC16_Q11,
                                       32, 16384, 16, kTimeoutMs), "tx config")
        && checkTx(bladerf_enable_module(dev_, tx_, true), "enable TX");
    return txActive_;
}

bool BladeRfDevice::setTx(uint64_t freqHz, int gainDb) {
    return checkTx(bladerf_set_frequency(dev_, tx_, freqHz), "tx frequency")
        && checkTx(bladerf_set_gain(dev_, tx_, gainDb), "tx gain");
}

bool BladeRfDevice::send(const std::vector<int16_t>& iq) {
    return checkTx(bladerf_sync_tx(dev_, iq.data(), static_cast<unsigned>(iq.size() / 2),
                                   nullptr, kTimeoutMs), "tx");
}

void BladeRfDevice::stopTx() {
    std::lock_guard<std::mutex> lock(setup_);
    if (dev_) bladerf_enable_module(dev_, tx_, false);
    txActive_ = false;
}
