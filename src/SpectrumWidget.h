#pragma once
#include "Spectrum.h"
#include <QImage>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QWidget>
#include <algorithm>
#include <cmath>
#include <deque>

// Спектр и водопад с общей осью частот, масштабом и маркерами
class SpectrumWidget : public QWidget {
public:
    explicit SpectrumWidget(QWidget* parent = nullptr) : QWidget(parent) {
        setMinimumSize(600, 420);
        setCursor(Qt::CrossCursor);
        setMouseTracking(true);  // события мыши и без нажатой кнопки
    }
    void setLevels(double gain, double offset) { gain_ = gain; offset_ = offset; update(); }
    void setMaxHold(bool on) { hold_ = on; max_.clear(); update(); }
    void setPeakSearch(bool on) { peak_ = on; update(); }
    void setColorRange(double low, double high) { low_ = low; high_ = high; update(); }
    void setDepth(int depth) {
        depth_ = depth;
        while (static_cast<int>(rows_.size()) > depth_) rows_.pop_back();
        update();
    }
    // Маркер на заданной частоте; false, если нет данных или частота вне диапазона
    bool setMarker(int index, double mhz) {
        if (frame_.db.size() < 2 || mhz < start_ || mhz > stop_) return false;
        marker_[index] = mhz;
        if (mhz < lo_ || mhz > hi_) setView(mhz - (hi_ - lo_) / 2, hi_ - lo_);
        update();
        return true;
    }
    void clear() { frame_ = {}; max_.clear(); rows_.clear(); update(); }

    void setFrame(const SpectrumFrame& frame) {
        if (frame.startMHz != start_ || frame.stopMHz != stop_) {  // новый диапазон
            start_ = lo_ = frame.startMHz;
            stop_ = hi_ = frame.stopMHz;
            marker_[0] = marker_[1] = -1;
            rows_.clear();
        }
        frame_ = frame;
        if (hold_) {
            if (max_.size() != frame.db.size()) max_ = frame.db;
            for (size_t k = 0; k < max_.size(); ++k) max_[k] = std::max(max_[k], frame.db[k]);
        }
        if (frame.complete) addRow();
        update();
    }

protected:
    void wheelEvent(QWheelEvent* e) override {
        if (frame_.db.size() < 2) return;
        const double at = mhzAt(e->position().x());
        const double factor = std::pow(0.8, e->angleDelta().y() / 120.0);
        const double full = stop_ - start_;
        const double span = std::clamp((hi_ - lo_) * factor, std::min(0.1, full), full);
        setView(at - span * (at - lo_) / (hi_ - lo_), span);
    }
    void mousePressEvent(QMouseEvent* e) override {
        pressX_ = e->position().x();
        pressLo_ = lo_;
        dragged_ = false;
    }
    void mouseMoveEvent(QMouseEvent* e) override {
        cursor_ = e->position();
        update();
        if (!(e->buttons() & Qt::LeftButton)) return;
        const double dx = e->position().x() - pressX_;
        if (std::abs(dx) > 4) dragged_ = true;
        if (dragged_) setView(pressLo_ - dx / plotWidth() * (hi_ - lo_), hi_ - lo_);
    }
    void mouseReleaseEvent(QMouseEvent* e) override {
        if (dragged_ || frame_.db.size() < 2) return;
        if (e->button() == Qt::MiddleButton) marker_[0] = marker_[1] = -1;
        else {
            // маркер прилипает к максимуму в пределах ±5 пикселей
            const double x = e->position().x();
            const size_t k = maxIndex(mhzAt(x - 5), mhzAt(x + 5));
            marker_[e->button() == Qt::RightButton ? 1 : 0] = freqOf(k);
        }
        update();
    }
    void mouseDoubleClickEvent(QMouseEvent*) override {
        marker_[0] = marker_[1] = -1;  // первый щелчок пары успел поставить маркер
        dragged_ = true;
        setView(start_, stop_ - start_);
    }

    void leaveEvent(QEvent*) override {
        cursor_ = {-1, -1};
        update();
    }

    void paintEvent(QPaintEvent*) override {
        QPainter p(this);
        p.fillRect(rect(), Qt::black);
        const QRectF r(kLeft, 10, plotWidth(), height() * 0.55 - 35);
        for (int db = 0; db >= -140; db -= 20) {
            const double y = r.top() - r.height() * db / 140.0;
            p.setPen(QColor(60, 60, 60));
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y));
            p.setPen(Qt::lightGray);
            p.drawText(QPointF(5, y + 4), QString::number(db));
        }
        p.drawText(r.topLeft() + QPointF(8, 16), offset_ == 0 ? "Без калибровки (не дБм)" : "дБм");
        if (frame_.db.size() < 2) {
            p.drawText(r, Qt::AlignCenter, "Нет данных: нажмите «Старт»");
            return;
        }
        drawWaterfall(p, QRectF(r.left(), r.bottom() + 28, r.width(), height() - r.bottom() - 36));
        p.setPen(Qt::lightGray);
        for (int i = 0; i <= 4; ++i) {
            const double x = r.left() + r.width() * i / 4;
            p.drawText(QPointF(x - 20, r.bottom() + 18),
                       QString::number(lo_ + (hi_ - lo_) * i / 4, 'f', 3));
        }
        p.drawText(r.topRight() + QPointF(-160, 16),
                   QString("Проход: %1 мс").arg(frame_.sweepMs, 0, 'f', 0));
        if (hold_) trace(p, r, max_, QColor(255, 70, 70));
        trace(p, r, frame_.db, QColor(255, 235, 0));

        int line = 34;
        auto mark = [&](const QString& name, double mhz, const QColor& color) {
            const double level = levelAt(indexOf(mhz));
            p.setPen(color);
            p.drawText(r.topLeft() + QPointF(8, line), QString("%1: %2 МГц, %3")
                           .arg(name).arg(mhz, 0, 'f', 3).arg(level, 0, 'f', 1));
            line += 18;
            if (mhz < lo_ || mhz > hi_) return;
            const QPointF pt(xOf(mhz), yOf(r, level));
            p.drawEllipse(pt, 5, 5);
            // у пика подписываем мощность, у маркеров имя
            const QString tag = name == "Пик" ? QString("%1 %2").arg(level, 0, 'f', 1)
                                    .arg(offset_ == 0 ? "отн. дБ" : "дБм") : name;
            const double shift = pt.x() > r.right() - 90 ? -85 : 7;  // не выходить за край
            p.drawText(pt + QPointF(shift, -5), tag);
        };
        if (peak_) mark("Пик", freqOf(maxIndex(lo_, hi_)), Qt::white);
        if (marker_[0] >= 0) mark("M1", marker_[0], QColor(0, 220, 255));
        if (marker_[1] >= 0) mark("M2", marker_[1], QColor(255, 90, 255));
        if (marker_[0] >= 0 && marker_[1] >= 0) {
            p.setPen(Qt::white);
            p.drawText(r.topLeft() + QPointF(8, line), QString("Δ: %1 МГц, %2 дБ")
                .arg(marker_[1] - marker_[0], 0, 'f', 3)
                .arg(levelAt(indexOf(marker_[1])) - levelAt(indexOf(marker_[0])), 0, 'f', 1));
        }
        drawCursor(p, r);
    }

private:
    static constexpr int kColumns = 8192;  // разрешение строки водопада
    static constexpr double kLeft = 45;

    double plotWidth() const { return width() - 75; }
    double mhzAt(double x) const { return lo_ + (x - kLeft) / plotWidth() * (hi_ - lo_); }
    double xOf(double mhz) const { return kLeft + (mhz - lo_) / (hi_ - lo_) * plotWidth(); }
    double yOf(const QRectF& r, double level) const {
        return r.top() - r.height() * std::clamp(level, -140.0, 0.0) / 140.0;
    }
    size_t indexOf(double mhz) const {
        const double k = (mhz - start_) / (stop_ - start_) * (frame_.db.size() - 1);
        return static_cast<size_t>(std::clamp(std::round(k), 0.0, frame_.db.size() - 1.0));
    }
    double freqOf(size_t k) const { return start_ + (stop_ - start_) * k / (frame_.db.size() - 1); }
    double levelAt(size_t k) const { return frame_.db[k] - gain_ + offset_; }
    size_t maxIndex(double from, double to) const {
        const auto first = frame_.db.begin() + indexOf(from);
        return std::max_element(first, frame_.db.begin() + indexOf(to) + 1) - frame_.db.begin();
    }
    void setView(double lo, double span) {
        lo_ = std::max(start_, std::min(lo, stop_ - span));
        hi_ = lo_ + span;
        update();
    }

    void trace(QPainter& p, const QRectF& r, const std::vector<float>& data, const QColor& color) {
        if (data.size() != frame_.db.size()) return;
        const size_t a = indexOf(lo_), n = indexOf(hi_) - a + 1;
        const size_t count = std::min(n, static_cast<size_t>(r.width()) + 1);
        if (count < 2) return;
        QPainterPath path;
        for (size_t i = 0; i < count; ++i) {
            // максимум по группе бинов, чтобы не терять узкие пики
            const float top = *std::max_element(data.begin() + a + i * n / count,
                                                data.begin() + a + (i + 1) * n / count);
            const QPointF pt(r.left() + r.width() * i / (count - 1), yOf(r, top - gain_ + offset_));
            if (i == 0) path.moveTo(pt); else path.lineTo(pt);
        }
        p.setPen(color);
        p.drawPath(path);
    }

    void drawCursor(QPainter& p, const QRectF& r) {
        if (!r.contains(cursor_)) return;
        const double mhz = mhzAt(cursor_.x());
        const double half = (hi_ - lo_) / r.width() / 2;  // полпикселя по частоте
        const double level = levelAt(maxIndex(mhz - half, mhz + half));
        p.setPen(QPen(QColor(150, 150, 150), 1, Qt::DashLine));
        p.drawLine(QPointF(cursor_.x(), r.top()), QPointF(cursor_.x(), r.bottom()));
        const QString text = QString("%1 МГц  %2 %3").arg(mhz, 0, 'f', 3).arg(level, 0, 'f', 1)
                                 .arg(offset_ == 0 ? "отн. дБ" : "дБм");
        QRectF box = p.fontMetrics().boundingRect(text).adjusted(-5, -3, 5, 3);
        box.moveTopLeft(cursor_ + QPointF(14, 10));
        if (box.right() > r.right()) box.moveRight(cursor_.x() - 10);
        if (box.bottom() > r.bottom()) box.moveBottom(cursor_.y() - 10);
        p.fillRect(box, QColor(40, 40, 40, 230));
        p.setPen(Qt::white);
        p.drawText(box, Qt::AlignCenter, text);
    }

    void addRow() {
        const size_t n = frame_.db.size(), count = std::min<size_t>(n, kColumns);
        std::vector<float> row(count);
        for (size_t i = 0; i < count; ++i)
            row[i] = *std::max_element(frame_.db.begin() + i * n / count,
                                       frame_.db.begin() + (i + 1) * n / count);
        rows_.push_front(std::move(row));  // новые строки сверху
        if (static_cast<int>(rows_.size()) > depth_) rows_.pop_back();
    }

    void drawWaterfall(QPainter& p, const QRectF& area) {
        if (rows_.empty()) return;
        QImage image(std::max(1, static_cast<int>(area.width())), depth_, QImage::Format_RGB32);
        image.fill(Qt::black);
        const double cols = static_cast<double>(rows_.front().size());
        const double left = (lo_ - start_) / (stop_ - start_) * cols;
        const double step = (hi_ - lo_) / (stop_ - start_) * cols / image.width();
        for (int y = 0; y < static_cast<int>(rows_.size()); ++y) {
            auto line = reinterpret_cast<QRgb*>(image.scanLine(y));
            const auto& row = rows_[y];
            for (int x = 0; x < image.width(); ++x) {
                const size_t a = std::min(static_cast<size_t>(left + x * step), row.size() - 1);
                const size_t b = std::clamp(static_cast<size_t>(left + (x + 1) * step),
                                            a + 1, row.size());
                const float top = *std::max_element(row.begin() + a, row.begin() + b);
                const double t = std::clamp((top - gain_ + offset_ - low_)
                                            / std::max(1.0, high_ - low_), 0.0, 1.0);
                line[x] = QColor::fromHsvF((1 - t) * 0.67, 1.0, std::min(1.0, 0.15 + t * 2)).rgb();
            }
        }
        p.drawImage(area, image);
    }

    SpectrumFrame frame_;
    std::vector<float> max_;
    std::deque<std::vector<float>> rows_;
    double start_ = 0, stop_ = 0, lo_ = 0, hi_ = 0;  // весь диапазон и видимая часть
    double marker_[2] = {-1, -1};                    // МГц, -1 = нет
    double gain_ = 30, offset_ = 0, low_ = -120, high_ = -50;
    double pressX_ = 0, pressLo_ = 0;
    QPointF cursor_{-1, -1};
    int depth_ = 200;
    bool hold_ = false, peak_ = false, dragged_ = false;
};
