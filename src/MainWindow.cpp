#include "MainWindow.h"
#include <QCoreApplication>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QStandardPaths>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QScrollArea>
#include <QVBoxLayout>

MainWindow::MainWindow() {
    setWindowTitle("bladeRF 2.0");
    auto spin = [](double value, double min, double max, int decimals = 3) {
        auto box = new QDoubleSpinBox;
        box->setDecimals(decimals);
        box->setRange(min, max);
        box->setValue(value);
        return box;
    };
    auto slider = [](int value) {
        auto bar = new QSlider(Qt::Horizontal);
        bar->setRange(-160, 20);
        bar->setValue(value);
        return bar;
    };
    connect_ = new QPushButton("Connect");
    scan_ = new QPushButton("Scan to CSV");
    live_ = new QPushButton("Start");
    stop_ = new QPushButton("Stop");
    record_ = new QPushButton("Record IQ");
    status_ = new QLabel("Not connected");
    channel_ = new QComboBox;
    channel_->addItems({"RX1", "RX2"});
    peak_ = new QCheckBox("Peak Search");
    hold_ = new QCheckBox("Max Hold");
    quick_ = new QCheckBox("Quick tune");
    quick_->setChecked(true);
    from_ = spin(400, 70, 6000);
    to_ = spin(700, 70, 6000);
    step_ = spin(1, 0.01, 100);
    gain_ = spin(30, 0, 60, 0);
    offset_ = spin(0, -200, 200);
    low_ = slider(-100);
    high_ = slider(-20);
    depth_ = spin(200, 10, 1000, 0);
    recFreq_ = spin(100, 70, 6000);
    recRate_ = spin(2, 0.6, 40);
    recTime_ = spin(5, 0.1, 3600);
    log_ = new QPlainTextEdit;
    log_->setReadOnly(true);
    log_->setMaximumBlockCount(5000);
    log_->setMaximumHeight(110);
    plot_ = new SpectrumWidget;
    tx_ = new TxPanel;

    // секция приёма
    auto rx = new QGroupBox("Receive");
    auto form = new QFormLayout(rx);
    auto header = [form](const char* text) {
        form->addRow(new QLabel(QString("<b>%1</b>").arg(text)));
    };
    auto pair = [form](QWidget* a, QWidget* b) {
        auto row = new QHBoxLayout;
        row->addWidget(a);
        row->addWidget(b);
        form->addRow(row);
    };
    form->addRow("Channel", channel_);
    form->addRow("From, MHz", from_);
    form->addRow("To, MHz", to_);
    form->addRow("Gain, dB", gain_);
    pair(live_, stop_);
    pair(peak_, hold_);
    form->addRow(quick_);
    auto smooth = new QCheckBox("Spectrum smoothing");
    smooth->setChecked(true);
    connect(smooth, &QCheckBox::toggled, this, [](bool on) { g_smooth = on; });
    form->addRow(smooth);
    form->addRow("dBm offset", offset_);
    auto markAt = spin(100, 47, 6000);
    auto markRow = new QHBoxLayout;
    markRow->addWidget(markAt, 1);
    for (int i = 0; i < 2; ++i) {
        auto button = new QPushButton(QString("M%1").arg(i + 1));
        button->setFixedWidth(40);
        markRow->addWidget(button);
        connect(button, &QPushButton::clicked, this, [this, markAt, i] {
            if (!plot_->setMarker(i, markAt->value()))
                setStatus("Error: frequency is outside the span or there is no data");
        });
    }
    form->addRow("Marker, MHz", markRow);
    header("Waterfall");
    for (auto [text, bar] : {std::pair{"Color: min", low_}, {"Color: max", high_}}) {
        auto value = new QLabel(QString::number(bar->value()));
        value->setMinimumWidth(36);
        connect(bar, &QSlider::valueChanged, value, qOverload<int>(&QLabel::setNum));
        auto row = new QHBoxLayout;
        row->addWidget(bar, 1);
        row->addWidget(value);
        form->addRow(text, row);
    }
    form->addRow("Rows", depth_);
    header("Audio receiver");
    auto station = spin(100, 70.5, 6000, 4);
    station->setSingleStep(0.1);
    auto mode = new QComboBox;
    mode->addItems({"WFM (broadcast)", "NFM (radios)", "AM (airband)", "USB", "LSB"});
    connect(mode, &QComboBox::currentIndexChanged, this, [this, station](int index) {
        fm_.mode = index;
        const double steps[] = {0.1, 0.0125, 0.005, 0.0001, 0.0001};  // МГц
        station->setSingleStep(steps[index]);
    });
    auto volume = new QSlider(Qt::Horizontal);
    volume->setRange(0, 100);
    volume->setValue(50);
    listen_ = new QPushButton("Listen");
    form->addRow("Mode", mode);
    form->addRow("Frequency, MHz", station);
    form->addRow("Volume", volume);
    form->addRow(listen_);
    connect(station, &QDoubleSpinBox::valueChanged, this, [this](double v) { fm_.mhz = v; });
    connect(volume, &QSlider::valueChanged, this, [this](int v) { fm_.volume = v; });
    connect(listen_, &QPushButton::clicked, this, [this] { startFm(); });
    header("Scan to file");
    form->addRow("Step, MHz", step_);
    form->addRow(scan_);
    header("Record IQ");
    form->addRow("Frequency, MHz", recFreq_);
    form->addRow("MS/s", recRate_);
    form->addRow("Seconds", recTime_);
    form->addRow(record_);

    auto side = new QWidget;
    auto column = new QVBoxLayout(side);
    column->addWidget(rx);
    column->addWidget(tx_);
    column->addStretch();
    rx->setFixedWidth(300);
    auto scroll = new QScrollArea;
    scroll->setWidget(side);
    scroll->setWidgetResizable(true);
    scroll->setFixedWidth(345);
    scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);

    auto top = new QHBoxLayout;
    top->addWidget(connect_);
    top->addWidget(status_, 1);
    auto left = new QVBoxLayout;
    left->addLayout(top);
    left->addWidget(plot_, 1);
    left->addWidget(log_);
    auto outer = new QHBoxLayout(this);
    outer->addLayout(left, 1);
    outer->addWidget(scroll);

    connect(connect_, &QPushButton::clicked, this, [this] { connectDevice(); });
    connect(scan_, &QPushButton::clicked, this, [this] { startScan(); });
    connect(live_, &QPushButton::clicked, this, [this] { startSpectrum(); });
    connect(stop_, &QPushButton::clicked, this, [this] { journal("Stop pressed (receive)"); cancel_ = true; });
    connect(record_, &QPushButton::clicked, this, [this] { startRecord(); });
    connect(tx_->start, &QPushButton::clicked, this, [this] { startTransmit(); });
    connect(tx_->stop, &QPushButton::clicked, this, [this] { journal("Stop TX pressed"); txCancel_ = true; });
    auto levels = [this] { plot_->setLevels(gain_->value(), offset_->value()); };
    connect(gain_, &QDoubleSpinBox::valueChanged, this, levels);
    connect(offset_, &QDoubleSpinBox::valueChanged, this, levels);
    connect(peak_, &QCheckBox::toggled, this, [this](bool on) { plot_->setPeakSearch(on); });
    connect(hold_, &QCheckBox::toggled, this, [this](bool on) { plot_->setMaxHold(on); });
    auto colors = [this] { plot_->setColorRange(low_->value(), high_->value()); };
    connect(low_, &QSlider::valueChanged, this, colors);
    connect(high_, &QSlider::valueChanged, this, colors);
    connect(depth_, &QDoubleSpinBox::valueChanged, this,
            [this](double rows) { plot_->setDepth(static_cast<int>(rows)); });
    updateButtons();
    journal("=== Application started. Log, CSV and IQ folder: " + dataDir() + "/logs ===");
    resize(1350, 820);
}

// Зелёный: успех, красный: ошибка
void MainWindow::setStatus(const QString& text) {
    status_->setText(text);
    const QString style = text.startsWith("Success") ? "color: #1a9c2f; font-weight: bold;"
                        : text.startsWith("Error") ? "color: #d32f2f; font-weight: bold;" : "";
    if (status_->styleSheet() != style) status_->setStyleSheet(style);
}

MainWindow::~MainWindow() {
    journal("=== Application closed ===");
    stopWorker();
    stopTransmit();
}

void MainWindow::connectDevice() {
    const bool ok = device_.open();
    setStatus(ok ? QString("Success: bladeRF connected")
                        : "Error: " + QString::fromStdString(device_.lastError()));
    journal(status_->text());
    connected_ = ok;
    scan_->setEnabled(ok);
    live_->setEnabled(ok);
    record_->setEnabled(ok);
    updateButtons();
}

void MainWindow::setBusy(bool busy) {
    rxBusy_ = busy;
    if (!busy) live_on_ = recording_ = scanning_ = false;
    updateButtons();
}

void MainWindow::updateButtons() {
    connect_->setEnabled(!rxBusy_ && !txBusy_);
    scan_->setEnabled(connected_ && !rxBusy_);
    live_->setEnabled(connected_ && !rxBusy_);
    record_->setEnabled(connected_ && !rxBusy_ && !txBusy_);
    stop_->setEnabled(rxBusy_);
    listen_->setEnabled(connected_ && !rxBusy_ && !txBusy_);
    tx_->start->setEnabled(connected_ && !txBusy_ && !recording_ && !scanning_);
    tx_->stop->setEnabled(txBusy_);
    for (auto box : {from_, to_, step_, gain_, recFreq_, recRate_, recTime_})
        box->setEnabled(!rxBusy_);
    channel_->setEnabled(!rxBusy_);
    quick_->setEnabled(!rxBusy_);
}

void MainWindow::stopWorker() {
    ++run_;
    cancel_ = true;
    if (worker_.joinable()) worker_.join();
}

void MainWindow::finished(bool ok) {
    setBusy(false);
    if (ok) {
        setStatus("Done");
        return;
    }
    setStatus("Error: " + QString::fromStdString(device_.lastError()));
    journal(status_->text());
    stopTransmit();  // нельзя закрывать плату, пока поток передачи работает
    device_.close();
    connected_ = false;
    updateButtons();
}

void MainWindow::startScan() {
    const ScanSettings s{from_->value(), to_->value(), step_->value()};
    if (s.startMHz > s.stopMHz) {
        setStatus("Error: start frequency is above stop frequency");
        return;
    }
    journal(QString("Scan: %1-%2 MHz, step %3, RX%4").arg(s.startMHz).arg(s.stopMHz).arg(s.stepMHz).arg(channel_->currentIndex() + 1));
    stopWorker();
    cancel_ = false;
    scanning_ = true;
    setBusy(true);
    setStatus("Scanning...");
    device_.setChannel(channel_->currentIndex());
    device_.setQuickTune(quick_->isChecked());
    const std::filesystem::path dir =
        (dataDir() + "/logs").toStdWString();
    worker_ = std::thread([this, s, dir, run = run_] {
        const bool ok = runScan(device_, s, dir, cancel_, [this](const std::wstring& line) {
            QMetaObject::invokeMethod(this, [this, line] {
                journal(QString::fromStdWString(line));
            }, Qt::QueuedConnection);
        });
        QMetaObject::invokeMethod(this, [this, ok, run] { if (run == run_) finished(ok); }, Qt::QueuedConnection);
    });
}

void MainWindow::startSpectrum() {
    const double start = from_->value(), end = to_->value();
    const int gain = static_cast<int>(gain_->value());
    if (end - start < 0.1) {
        setStatus("Error: \"To\" must exceed \"From\" by at least 0.1 MHz");
        return;
    }
    journal(QString("Spectrum: %1-%2 MHz, gain %3, RX%4").arg(start).arg(end).arg(gain).arg(channel_->currentIndex() + 1));
    stopWorker();
    cancel_ = false;
    live_on_ = true;
    setBusy(true);
    setStatus("Starting receiver...");
    device_.setChannel(channel_->currentIndex());
    device_.setQuickTune(quick_->isChecked());
    plot_->clear();
    worker_ = std::thread([this, start, end, gain, run = run_] {
        const bool ok = runSpectrum(device_, start, end, gain, cancel_, [this](const SpectrumFrame& f) {
            QMetaObject::invokeMethod(this, [this, f] {
                plot_->setFrame(f);
                setStatus("Real-time spectrum");
            }, Qt::QueuedConnection);
        });
        QMetaObject::invokeMethod(this, [this, ok, run] { if (run == run_) finished(ok); }, Qt::QueuedConnection);
    });
}

void MainWindow::startRecord() {
    const RecordSettings s{recFreq_->value(), recRate_->value(), recTime_->value(),
                           static_cast<int>(gain_->value())};
    journal(QString("IQ recording: %1 MHz, %2 MS/s, %3 s, gain %4, RX%5").arg(s.centerMHz).arg(s.rateMsps).arg(s.seconds).arg(s.gainDb).arg(channel_->currentIndex() + 1));
    stopWorker();
    cancel_ = false;
    recording_ = true;
    setBusy(true);
    setStatus("Recording IQ...");
    device_.setChannel(channel_->currentIndex());
    const std::filesystem::path dir =
        (dataDir() + "/logs").toStdWString();
    worker_ = std::thread([this, s, dir, run = run_] {
        const bool ok = runRecord(device_, s, dir, cancel_, [this](const std::wstring& line) {
            QMetaObject::invokeMethod(this, [this, line] {
                journal(QString::fromStdWString(line));
            }, Qt::QueuedConnection);
        });
        QMetaObject::invokeMethod(this, [this, ok, run] { if (run == run_) finished(ok); }, Qt::QueuedConnection);
    });
}

void MainWindow::startTransmit() {
    const TxSettings s = tx_->settings();
    if (s.sweep && s.startMHz > s.stopMHz) {
        setStatus("Error: sweep start frequency is above stop frequency");
        return;
    }
    journal(QString("Transmit TX%1: %2 MHz%3, gain %4").arg(s.channel + 1).arg(s.startMHz).arg(s.sweep ? QString(" - %1 MHz, step %2, %3 ms").arg(s.stopMHz).arg(s.stepMHz).arg(s.dwellMs) : QString()).arg(s.sweep ? QString("%1..%2").arg(s.startGain).arg(s.stopGain) : QString::number(s.startGain)));
    stopTransmit();
    const bool resume = live_on_;  // спектр перезапустим уже в дуплексном режиме
    if (resume) { stopWorker(); setBusy(false); }
    if (!device_.startTx(s.channel)) {
        {
            setStatus("Error TX: " + QString::fromStdString(device_.txError()));
            journal(status_->text());
        }
        device_.stopTx();
    } else {
        txCancel_ = false;
        txBusy_ = true;
        txWorker_ = std::thread([this, s, run = txRun_] {
            const bool ok = runTransmit(device_, s, txCancel_, [this](const std::wstring& line) {
                QMetaObject::invokeMethod(this, [this, line] {
                    journal(QString::fromStdWString(line));
                }, Qt::QueuedConnection);
            });
            QMetaObject::invokeMethod(this, [this, ok, run] { if (run == txRun_) transmitFinished(ok); },
                                      Qt::QueuedConnection);
        });
    }
    updateButtons();
    if (resume) startSpectrum();
}

void MainWindow::stopTransmit() {
    ++txRun_;
    txCancel_ = true;
    if (txWorker_.joinable()) txWorker_.join();
    txBusy_ = false;
}

void MainWindow::transmitFinished(bool ok) {
    txBusy_ = false;
    if (!ok) {
            setStatus("Error TX: " + QString::fromStdString(device_.txError()));
            journal(status_->text());
        }
    else journal("Transmission stopped");
    updateButtons();
}

void MainWindow::startFm() {
    const int gain = static_cast<int>(gain_->value());
    journal(QString("Audio: mode %4, %1 MHz, gain %2, RX%3").arg(fm_.mhz.load()).arg(gain).arg(channel_->currentIndex() + 1).arg(QStringList{"WFM", "NFM", "AM", "USB", "LSB"}[fm_.mode]));
    stopWorker();
    cancel_ = false;
    recording_ = true;  // как и запись, несовместимо с передачей
    setBusy(true);
    setStatus("Listening (press Stop to end)");
    device_.setChannel(channel_->currentIndex());
    worker_ = std::thread([this, gain, run = run_] {
        const bool ok = runFm(device_, gain, fm_, cancel_);
        QMetaObject::invokeMethod(this, [this, ok, run] { if (run == run_) finished(ok); },
                                  Qt::QueuedConnection);
    });
}

QString MainWindow::dataDir() {
    return QStandardPaths::writableLocation(QStandardPaths::DocumentsLocation) + "/bladerf";
}

// Строка попадает в окно и сразу в файл, чтобы пережить зависание
void MainWindow::journal(const QString& text) {
    log_->appendPlainText(text);
    const QDateTime now = QDateTime::currentDateTime();
    const QString dir = dataDir() + "/logs";  // общая папка с CSV и IQ
    QDir().mkpath(dir);
    QFile file(dir + "/app_" + now.toString("yyyyMMdd") + ".log");
    if (file.open(QIODevice::Append | QIODevice::Text))
        file.write((now.toString("HH:mm:ss.zzz ") + text + "\n").toUtf8());
}
