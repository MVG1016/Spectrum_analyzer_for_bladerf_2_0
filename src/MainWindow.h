#pragma once
#include "Recorder.h"
#include "FmRadio.h"
#include "TxPanel.h"
#include "SpectrumWidget.h"
#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QLabel>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QSlider>
#include <thread>

class MainWindow : public QWidget {
public:
    MainWindow();
    ~MainWindow() override;

private:
    void connectDevice();
    void startScan();
    void startSpectrum();
    void startRecord();
    void startFm();
    void journal(const QString& text);
    static QString dataDir();
    FmControls fm_;
    QPushButton* listen_ = nullptr;
    void startTransmit();
    void stopWorker();
    void setBusy(bool busy);
    void updateButtons();
    void setStatus(const QString& text);
    void stopTransmit();
    void transmitFinished(bool ok);
    std::thread txWorker_;
    std::atomic<bool> txCancel_{false};
    unsigned run_ = 0, txRun_ = 0;
    bool connected_ = false, rxBusy_ = false, txBusy_ = false;
    bool live_on_ = false, recording_ = false, scanning_ = false;
    void finished(bool ok);

    QPushButton *connect_, *scan_, *live_, *stop_;
    QDoubleSpinBox *from_, *to_, *step_, *gain_, *offset_, *depth_, *recFreq_ = nullptr, *recRate_ = nullptr,
                   *recTime_ = nullptr;
    QPushButton* record_ = nullptr;
    TxPanel* tx_ = nullptr;
    QSlider *low_, *high_;
    QLabel* status_;
    QComboBox* channel_;
    QCheckBox *peak_, *hold_, *quick_;
    QPlainTextEdit* log_;
    SpectrumWidget* plot_;
    BladeRfDevice device_;
    std::thread worker_;
    std::atomic<bool> cancel_{false};
};
