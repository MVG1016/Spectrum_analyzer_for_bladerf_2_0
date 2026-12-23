#include "Spectrum.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <thread>

namespace {
const size_t kFft = 2048;
const double kPi = 3.14159265358979323846;

void fft(std::vector<std::complex<double>>& a) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j |= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        const auto step = std::polar(1.0, -2 * kPi / len);
        for (size_t i = 0; i < n; i += len) {
            std::complex<double> w = 1;
            for (size_t k = 0; k < len / 2; ++k, w *= step) {
                const auto u = a[i + k], v = a[i + k + len / 2] * w;
                a[i + k] = u + v;
                a[i + k + len / 2] = u - v;
            }
        }
    }
}

// Усреднённый спектр мощности в dBFS с окном Ханна
std::vector<float> spectrumDb(const std::vector<int16_t>& iq) {
    const size_t segments = iq.size() / 2 / kFft;
    std::vector<double> power(kFft, 0);
    std::vector<std::vector<double>> parts(kFft);
    std::vector<std::complex<double>> x(kFft);
    for (size_t s = 0; s < segments; ++s) {
        for (size_t k = 0; k < kFft; ++k) {
            const double w = 0.5 - 0.5 * std::cos(2 * kPi * k / kFft);
            const size_t p = 2 * (s * kFft + k);
            x[k] = std::complex<double>(iq[p], iq[p + 1]) * (w / 2048.0);
        }
        fft(x);
        for (size_t k = 0; k < kFft; ++k) parts[k].push_back(std::norm(x[(k + kFft / 2) % kFft]));
    }
    // с фильтром берём 3/4 самых тихих замеров: короткие выбросы не попадают
    const size_t keep = g_smooth ? segments * 3 / 4 : segments;
    for (size_t k = 0; k < kFft; ++k) {
        std::sort(parts[k].begin(), parts[k].end());
        for (size_t s = 0; s < keep; ++s) power[k] += parts[k][s];
    }
    std::vector<float> db(kFft);
    const double scale = keep * (kFft / 2.0) * (kFft / 2.0);
    for (size_t k = 0; k < kFft; ++k)
        db[k] = static_cast<float>(10 * std::log10(power[k] / scale + 1e-15));
    return db;
}
}

bool runSpectrum(BladeRfDevice& device, double startMHz, double stopMHz, int gainDb,
                 const std::atomic<bool>& cancel,
                 const std::function<void(const SpectrumFrame&)>& onFrame) {
    const bool duplex = device.txActive();
    const double rate = duplex ? 30.72 : 61.44;          // МГц
    const double hole = 0.15;
    const double binMHz = rate / kFft;
    if (!device.startRx(duplex ? 30720000 : 61440000, duplex ? 28000000 : 56000000, gainDb))
        return false;
    if (duplex || (stopMHz - startMHz) > 1200) device.setQuickTune(false);
    const size_t points = static_cast<size_t>((stopMHz - startMHz) / binMHz) + 1;
    std::vector<int16_t> iq(8192 * 2), block(8192 * 2 * 4);
    SpectrumFrame frame{startMHz, startMHz + (points - 1) * binMHz, 0,
                        std::vector<float>(points, -200.0f)};
    std::vector<float> shape(kFft, 0);  // оценка неравномерности полосы приёма, дБ
    auto shown = std::chrono::steady_clock::now();
    bool ok = true;
    while (ok && !cancel) {
        const auto begin = std::chrono::steady_clock::now();
        const bool smooth = g_smooth;
        const double step = duplex ? (smooth ? 8.0 : 12.0) : (smooth ? 16.0 : 24.0);
        const double reach = duplex ? (smooth ? 9.0 : 13.0) : (smooth ? 18.0 : 25.0);
        const int tunes = static_cast<int>(std::ceil((stopMHz - startMHz) / step)) + 1;
        std::vector<float> sum(points, 0), weight(points, 0);
        std::vector<std::vector<float>> history(kFft);
        for (int t = 0; ok && t < tunes && !cancel; ++t) {
            const double center = (std::min)(startMHz + t * step, 6000.0);
            ok = device.capture(static_cast<uint64_t>(std::llround(center * 1e6)), iq);
            std::copy(iq.begin(), iq.end(), block.begin());
            for (int n = 1; ok && n < 4; ++n) {
                ok = device.read(iq);
                std::copy(iq.begin(), iq.end(), block.begin() + n * iq.size());
            }
            if (!ok) break;
            const auto db = spectrumDb(block);
            for (size_t k = 0; k < kFft; ++k) {
                const double off = (static_cast<double>(k) - kFft / 2) * binMHz;
                if (std::abs(off) < hole || std::abs(off) > reach) continue;
                history[k].push_back(db[k]);
                const long long i = std::llround((center + off - startMHz) / binMHz);
                if (i < 0 || i >= static_cast<long long>(points)) continue;
                if (smooth) {  // плавный переход: у края куска вес меньше
                    const float w = static_cast<float>(reach - std::abs(off) + 0.05);
                    sum[i] += w * (db[k] - shape[k]);
                    weight[i] += w;
                    frame.db[i] = sum[i] / weight[i];
                } else {       // быстрая склейка по максимуму
                    sum[i] = weight[i] > 0 ? (std::max)(sum[i], db[k]) : db[k];
                    weight[i] = 1;
                    frame.db[i] = sum[i];
                }
            }
            const auto now = std::chrono::steady_clock::now();
            frame.complete = t + 1 == tunes;
            if (frame.complete) {
                frame.sweepMs = std::chrono::duration<double, std::milli>(now - begin).count();
                std::this_thread::sleep_until(shown + std::chrono::milliseconds(30));
            }
            if (frame.complete || now - shown >= std::chrono::milliseconds(40)) {
                onFrame(frame);
                shown = std::chrono::steady_clock::now();
            }
        }
        // Медиана по всем перестройкам отсекает сигналы и оставляет форму полосы
        if (!ok || cancel || tunes < 8) continue;
        std::vector<float> median(kFft, 0), used;
        for (size_t k = 0; k < kFft; ++k) {
            auto& h = history[k];
            if (h.empty()) continue;
            std::nth_element(h.begin(), h.begin() + h.size() / 2, h.end());
            median[k] = h[h.size() / 2];
            used.push_back(median[k]);
        }
        if (used.empty()) continue;
        std::nth_element(used.begin(), used.begin() + used.size() / 2, used.end());
        const float level = used[used.size() / 2];
        for (size_t k = 0; k < kFft; ++k) {
            float acc = 0;
            int n = 0;
            for (size_t j = k < 8 ? 0 : k - 8; j <= k + 8 && j < kFft; ++j)
                if (!history[j].empty()) { acc += median[j] - level; ++n; }
            if (n) shape[k] = 0.7f * shape[k] + 0.3f * (acc / n);
        }
    }
    device.stopRx();
    return ok;
}
