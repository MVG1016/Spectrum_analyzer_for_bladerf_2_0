#include "FmRadio.h"
#ifdef _WIN32
#include <windows.h>
#include <mmsystem.h>
#else
#include <csignal>
#include <cstdio>
#endif
#include <algorithm>
#include <cmath>
#include <complex>

namespace {
const double kPi = 3.14159265358979323846;
const double kRate = 1920000, kOffset = 240000;  // сигнал смещён от гетеродина

// КИХ-фильтр нижних частот с прореживанием
template <class T> class Decimator {
public:
    Decimator(double cutoff, int factor) : factor_(factor), taps_(97), line_(97 * 2) {
        double sum = 0;
        for (int i = 0; i < 97; ++i) {
            const int m = i - 48;
            const double s = m ? std::sin(2 * kPi * cutoff * m) / (kPi * m) : 2 * cutoff;
            taps_[i] = static_cast<float>(s * (0.54 - 0.46 * std::cos(2 * kPi * i / 96)));
            sum += taps_[i];
        }
        for (auto& t : taps_) t = static_cast<float>(t / sum);
    }
    bool push(T x, T& out) {
        line_[pos_] = line_[pos_ + 97] = x;
        pos_ = (pos_ + 1) % 97;
        if (++count_ < factor_) return false;
        count_ = 0;
        T acc{};
        for (int i = 0; i < 97; ++i) acc += line_[pos_ + i] * taps_[i];
        out = acc;
        return true;
    }
private:
    int factor_, pos_ = 0, count_ = 0;
    std::vector<float> taps_;
    std::vector<T> line_;
};

#ifdef _WIN32
class AudioOut {
public:
    bool open() {
        WAVEFORMATEX f{WAVE_FORMAT_PCM, 1, 48000, 96000, 2, 16, 0};
        return waveOutOpen(&device_, WAVE_MAPPER, &f, 0, 0, CALLBACK_NULL) == MMSYSERR_NOERROR;
    }
    void write(short sample) {
        data_[index_][fill_++] = sample;
        if (fill_ < kSize) return;
        fill_ = 0;
        WAVEHDR& h = headers_[index_];
        if (h.dwFlags & WHDR_PREPARED) {
            if (!(h.dwFlags & WHDR_DONE)) return;  // очередь полна: пропускаем кусок
            waveOutUnprepareHeader(device_, &h, sizeof(h));
        }
        h = {};
        h.lpData = reinterpret_cast<LPSTR>(data_[index_]);
        h.dwBufferLength = sizeof(data_[index_]);
        waveOutPrepareHeader(device_, &h, sizeof(h));
        waveOutWrite(device_, &h, sizeof(h));
        index_ = (index_ + 1) % kCount;
    }
    ~AudioOut() {
        if (!device_) return;
        waveOutReset(device_);
        for (auto& h : headers_)
            if (h.dwFlags & WHDR_PREPARED) waveOutUnprepareHeader(device_, &h, sizeof(h));
        waveOutClose(device_);
    }
private:
    static const int kCount = 8, kSize = 2048;
    HWAVEOUT device_ = nullptr;
    WAVEHDR headers_[kCount]{};
    short data_[kCount][kSize]{};
    int index_ = 0, fill_ = 0;
};
#else
// Linux: звук передаётся системной утилите aplay (пакет alsa-utils)
class AudioOut {
public:
    bool open() {
        std::signal(SIGPIPE, SIG_IGN);  // закрытие aplay не должно завершать программу
        pipe_ = popen("aplay -q -t raw -f S16_LE -r 48000 -c 1", "w");
        return pipe_ != nullptr;
    }
    void write(short sample) { std::fwrite(&sample, sizeof(sample), 1, pipe_); }
    ~AudioOut() { if (pipe_) pclose(pipe_); }
private:
    FILE* pipe_ = nullptr;
};
#endif
}

bool runFm(BladeRfDevice& device, int gainDb, const FmControls& controls,
           const std::atomic<bool>& cancel) {
    AudioOut audio;
    if (!audio.open()) return false;
    if (!device.startRx(static_cast<uint32_t>(kRate), 1500000, gainDb)) return false;
    device.setQuickTune(false);

    using Complex = std::complex<float>;
    Decimator<Complex> channel(100000 / kRate, 8);      // 1.92 МГц -> 240 кГц
    Decimator<Complex> narrow(12000.0 / 240000, 5);     // 240 кГц -> 48 кГц (узкие режимы)
    Decimator<Complex> select(8000.0 / 48000, 1);       // фильтр текущего режима
    Decimator<float> sound(15000.0 / 240000, 5);        // звук WFM
    const auto step = std::polar(1.0, -2 * kPi * kOffset / kRate);
    const auto shift = std::polar(1.0, 2 * kPi * 1500 / 48000);  // середина полосы SSB
    std::complex<double> osc = 1, ssb = 1;
    Complex previous = 1, y, z;
    const float alpha = static_cast<float>(1 - std::exp(-1.0 / (48000 * 50e-6)));  // де-эмфазис 50 мкс
    float smooth = 0, mono = 0, carrier = 0, peak = 0.01f, gain = 0;
    double tuned = 0;
    int mode = -1;
    std::vector<int16_t> iq(8192 * 2);
    auto play = [&](float v) {
        audio.write(static_cast<short>(std::clamp(v * gain, -32767.0f, 32767.0f)));
    };
    auto discriminate = [&](Complex v, double sampleRate, double deviation) {
        const float out = std::arg(v * std::conj(previous))
                          * static_cast<float>(sampleRate / (2 * kPi * deviation));
        previous = v;
        return out;
    };
    bool ok = true;
    while (ok && !cancel) {
        const double mhz = controls.mhz;
        if (mhz != tuned) {
            ok = device.tune(static_cast<uint64_t>(std::llround(mhz * 1e6 - kOffset)));
            tuned = mhz;
        }
        ok = ok && device.read(iq);
        if (!ok) break;
        if (controls.mode != mode) {
            mode = controls.mode;
            const double cutoff = mode == NFM ? 8000 : mode == AM ? 5000 : 1350;
            select = Decimator<Complex>(cutoff / 48000, 1);
            carrier = 0;
            peak = 0.01f;
        }
        gain = controls.volume / 100.0f * 32000.0f;
        for (size_t k = 0; k < iq.size(); k += 2) {
            const std::complex<double> x = std::complex<double>(iq[k], iq[k + 1]) * osc;
            osc *= step;
            if (!channel.push(Complex(x), y)) continue;
            if (mode == WFM) {
                if (!sound.push(discriminate(y, 240000, 75000), mono)) continue;
                smooth += alpha * (mono - smooth);
                play(smooth);
                continue;
            }
            if (!narrow.push(y, z)) continue;
            const bool single = mode == USB || mode == LSB;
            // для SSB нужную боковую сдвигаем к нулю, фильтруем и возвращаем
            const Complex turn = single ? Complex(mode == USB ? std::conj(ssb) : ssb) : Complex(1);
            Complex v;
            select.push(z * turn, v);
            if (mode == NFM) {
                play(discriminate(v, 48000, 5000));
            } else if (mode == AM) {
                const float level = std::abs(v);
                carrier += 0.001f * (level - carrier);
                if (carrier > 0) play(0.7f * (level - carrier) / carrier);
            } else {
                const float audioOut = (v * std::conj(turn)).real();
                peak = (std::max)(std::abs(audioOut), peak * 0.9999f);  // АРУ
                play(0.7f * audioOut / (std::max)(peak, 2.0f));
                ssb *= shift;
            }
        }
        osc /= std::abs(osc);  // не даём накапливаться ошибке амплитуды
        ssb /= std::abs(ssb);
    }
    device.stopRx();
    return ok;
}
