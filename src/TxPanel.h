#pragma once
#include "Transmitter.h"
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QFormLayout>
#include <QGroupBox>
#include <QPushButton>

class TxPanel : public QGroupBox {
public:
    QPushButton* start = new QPushButton("Start transmitting");
    QPushButton* stop = new QPushButton("Stop TX");

    TxPanel() : QGroupBox("Transmit") {
        channel_->addItems({"TX1", "TX2"});
        mode_->addItems({"Single frequency", "Sweep"});
        auto form = new QFormLayout(this);
        form->addRow("Channel", channel_);
        form->addRow("Mode", mode_);
        form->addRow("Frequency / start, MHz", from_);
        form->addRow("Gain / start, dB", gainFrom_);
        form->addRow("Stop, MHz", to_);
        form->addRow("Stop gain, dB", gainTo_);
        form->addRow("Step, MHz", step_);
        form->addRow("Dwell time, ms", dwell_);
        form->addRow(start);
        form->addRow(stop);
        connect(mode_, &QComboBox::currentIndexChanged, this, [this] { updateMode(); });
        updateMode();
        setFixedWidth(300);
    }

    TxSettings settings() const {
        return {channel_->currentIndex(), mode_->currentIndex() == 1, from_->value(),
                to_->value(), step_->value(), static_cast<int>(gainFrom_->value()),
                static_cast<int>(gainTo_->value()), static_cast<int>(dwell_->value())};
    }

private:
    static QDoubleSpinBox* spin(double value, double min, double max, int decimals) {
        auto box = new QDoubleSpinBox;
        box->setDecimals(decimals);
        box->setRange(min, max);
        box->setValue(value);
        return box;
    }
    void updateMode() {
        for (auto box : {to_, gainTo_, step_, dwell_}) box->setEnabled(mode_->currentIndex() == 1);
    }

    QComboBox *channel_ = new QComboBox, *mode_ = new QComboBox;
    QDoubleSpinBox *from_ = spin(433.5, 47, 6000, 3), *to_ = spin(434.5, 47, 6000, 3),
                   *step_ = spin(0.1, 0.001, 1000, 3), *dwell_ = spin(200, 50, 60000, 0),
                   *gainFrom_ = spin(0, -20, 60, 0), *gainTo_ = spin(0, -20, 60, 0);
};
