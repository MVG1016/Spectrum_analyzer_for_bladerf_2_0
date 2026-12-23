# Spectrum Analyzer for bladeRF 2.0

Desktop application for the Nuand bladeRF 2.0 micro: spectrum analyzer with waterfall, CSV scanning, IQ recording, FM radio and a simple transmitter. Runs on Windows and Linux.

## Features

**Spectrum and waterfall**
- Sweeps any span within 70–6000 MHz (at least 0.1 MHz wide); RX1 or RX2.
- Waterfall aligned with the spectrum, with adjustable color limits and row count (10–1000).
- Mouse wheel zooms, left drag pans, double click shows the full span.
- Markers: left click sets M1, right click sets M2 (both snap to the nearest peak), middle click clears. A marker can also be placed at a typed frequency. The difference between M1 and M2 is displayed.
- Frequency and level readout at the cursor, Peak Search, Max Hold.
- Spectrum smoothing: overlapped sweep, passband flattening and spike suppression. Turn it off for faster sweeps or short bursts.
- Quick tune for faster sweeps (turned off automatically for spans over 1200 MHz and while transmitting).

**Other functions**
- **Scan to CSV:** average level at each frequency step, at a fixed 30 dB gain (`time;frequency_MHz;power_dBFS`).
- **IQ recording:** 0.6–40 MS/s, raw SC16 Q11, with a `.txt` file of parameters and the overrun count.
- **FM radio:** wideband FM, mono, 50 µs de-emphasis.
- **Transmitter:** TX1 or TX2, unmodulated carrier on one frequency or a looping frequency/gain sweep (47–6000 MHz).

The spectrum and CSV scan can run while transmitting (the spectrum is slower then). IQ recording and FM cannot.

### About power levels
The levels are **not calibrated**. The display shows `dBFS − gain + offset` and is marked "rel. dB" while the offset is 0. To get approximate dBm, feed a known signal and enter *real level − displayed level* as the dBm offset. The offset depends on frequency and gain.

## Installation on Windows 10/11

1. **bladeRF:** run the official [Windows installer](https://www.nuand.com/win_installers/) (drivers, library, headers). The project expects `C:\Program Files\bladeRF`.
2. **Compiler:** install [Visual Studio 2022 Build Tools](https://visualstudio.microsoft.com/downloads/) with *Desktop development with C++*.
3. **CMake 3.21+:** included in the Build Tools, or from [cmake.org](https://cmake.org/download/).
4. **Qt 6** (MSVC 64-bit), with the Qt online installer, or with Python:
   ```powershell
   py -m pip install aqtinstall
   py -m aqt install-qt windows desktop 6.8.3 win64_msvc2022_64 -O C:\Qt
   ```
5. **Check the board** (USB 3.0 port):
   ```powershell
   & "C:\Program Files\bladeRF\x64\bladeRF-cli.exe" -p
   ```
6. **Build and run** from the project folder:
   ```powershell
   cmake -S . -B build -A x64
   cmake --build build --config Release
   .\build\Release\bladerf.exe
   ```

For non-default paths add `-DBLADERF_DIR="..."` or `-DCMAKE_PREFIX_PATH="C:\Qt\<version>\msvc2022_64"`.

## Installation on Linux (Ubuntu / Debian)

1. **Install packages:**
   ```bash
   sudo apt update
   sudo apt install build-essential cmake pkg-config qt6-base-dev libbladerf-dev bladerf alsa-utils
   ```
2. **Allow access without `sudo`** (only if the board is not accessible). This rule gives every local user access:
   ```bash
   echo 'SUBSYSTEM=="usb", ATTR{idVendor}=="2cf0", ATTR{idProduct}=="5250", MODE="0666"' | sudo tee /etc/udev/rules.d/88-bladerf2.rules
   sudo udevadm control --reload-rules
   ```
   Reconnect the board, then check it with `bladeRF-cli -p`.
3. **Build and run:**
   ```bash
   cmake -S . -B build
   cmake --build build -j
   ./build/bladerf
   ```

## FPGA image
The FPGA must be configured. If the board does not load it from its own flash, download the image for your model (`hostedxA4.rbf`, `hostedxA5.rbf` or `hostedxA9.rbf`) from [nuand.com/fpga_images](https://www.nuand.com/fpga_images/) and put it in `%APPDATA%\Nuand\bladeRF\` (Windows) or `~/.config/Nuand/bladeRF/` (Linux).

## Application icon
`CMakeLists.txt` uses `icon.png`, `app.rc` and (on Windows) `icon.ico`. Keep them in the project root. `app.rc` contains one line:
```
IDI_ICON1 ICON "icon.ico"
```

## Usage
1. Click **Connect**.
2. Set *From*, *To*, gain and channel, then click **Start**. Click **Stop** before changing them.

CSV files, IQ recordings and the application log are saved to `Documents/bladerf/logs`. IQ files are large: 4 bytes per sample (8 MB/s at 2 MS/s).

Reading a recording in Python:
```python
import numpy as np
raw = np.fromfile("file.sc16q11", dtype=np.int16)
iq = (raw[0::2] + 1j * raw[1::2]) / 2048.0
```

## Project structure
| File in `src/` | Purpose |
|---|---|
| `main.cpp`, `MainWindow.*` | application and main window |
| `SpectrumWidget.h`, `TxPanel.h` | plot and transmit panel |
| `BladeRfDevice.*` | libbladeRF wrapper |
| `Spectrum.*`, `Scanner.*` | sweep, FFT, CSV scan |
| `Recorder.*`, `FmRadio.*`, `Transmitter.*` | recording, FM, transmission |

## Troubleshooting
- **No device available:** close other SDR programs and reconnect the board.
- **`rx` timeout:** use a USB 3.0 port and a good cable.
- **CMakeCache path error after moving the project:** delete `build` and configure again.
- **`LNK1168`:** the application is still running; close it (`taskkill /IM bladerf.exe /F`).
- **Freezes when restarting reception during transmission:** stop TX, reconnect the board and restart.


![alt text](/pics/Wideband_spectrum.png)