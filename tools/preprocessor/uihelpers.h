#pragma once

#include "theme.h"

#include <QDoubleSpinBox>
#include <QFrame>
#include <QHBoxLayout>
#include <QLabel>
#include <QToolButton>
#include <QVBoxLayout>
#include <QWidget>

namespace ui {

inline QLabel *label(const QString &text = {}, const QString &role = {})
{
    auto *l = new QLabel(text);
    if (!role.isEmpty())
        l->setProperty("role", role);
    l->setTextInteractionFlags(Qt::TextSelectableByMouse);
    return l;
}

inline QFrame *divider()
{
    auto *f = new QFrame;
    f->setObjectName(QStringLiteral("divider"));
    f->setFrameShape(QFrame::NoFrame);
    f->setFixedHeight(1);
    return f;
}

inline QDoubleSpinBox *spin(double lo, double hi, double value, int decimals = 6,
                            const QString &suffix = {}, int width = 0)
{
    auto *s = new QDoubleSpinBox;
    s->setRange(lo, hi);
    s->setDecimals(decimals);
    s->setValue(value);
    s->setKeyboardTracking(false);
    s->setAlignment(Qt::AlignRight);
    if (!suffix.isEmpty())
        s->setSuffix(QStringLiteral(" ") + suffix);
    if (width > 0)
        s->setFixedWidth(width);
    else
        s->setMinimumWidth(64);
    s->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
    return s;
}

inline QToolButton *iconButton(const QString &iconName, const QString &tip,
                               int size = 18)
{
    auto *b = new QToolButton;
    b->setIcon(theme::icon(iconName, QColor("#a9bfd3"), size));
    b->setIconSize(QSize(size, size));
    b->setToolTip(tip);
    b->setProperty("role", "icon");
    b->setCursor(Qt::PointingHandCursor);
    b->setAutoRaise(true);
    b->setFixedSize(30, 28);
    return b;
}

inline QWidget *labelled(const QString &text, QWidget *widget, int labelWidth = 58)
{
    auto *w = new QWidget;
    auto *h = new QHBoxLayout(w);
    h->setContentsMargins(0, 0, 0, 0);
    h->setSpacing(8);
    auto *l = label(text, QStringLiteral("dim"));
    l->setFixedWidth(labelWidth);
    h->addWidget(l);
    h->addWidget(widget, 1);
    return w;
}

class Card : public QFrame {
public:
    explicit Card(const QString &title = {}, QWidget *parent = nullptr)
        : QFrame(parent)
    {
        setProperty("card", true);
        setFrameShape(QFrame::NoFrame);
        m_body = new QVBoxLayout(this);
        m_body->setContentsMargins(13, 12, 13, 13);
        m_body->setSpacing(9);
        if (!title.isEmpty()) {
            auto *h = new QHBoxLayout;
            h->setContentsMargins(0, 0, 0, 0);
            h->setSpacing(7);
            h->addWidget(ui::label(title, QStringLiteral("section")));
            h->addStretch(1);
            m_badge = ui::label({}, QStringLiteral("badge"));
            m_badge->setObjectName(QStringLiteral("badge"));
            m_badge->setAlignment(Qt::AlignCenter);
            m_badge->hide();
            h->addWidget(m_badge);
            m_body->addLayout(h);
            m_header = h;
        }
    }

    void setBadge(const QString &text)
    {
        if (!m_badge)
            return;
        m_badge->setText(text);
        m_badge->setVisible(!text.isEmpty());
    }
    void add(QWidget *w, int stretch = 0) { m_body->addWidget(w, stretch); }
    void addLayout(QLayout *l, int stretch = 0) { m_body->addLayout(l, stretch); }
    QVBoxLayout *body() const { return m_body; }
    QLabel *badgeLabel() const { return m_badge; }

private:
    QVBoxLayout *m_body = nullptr;
    QHBoxLayout *m_header = nullptr;
    QLabel *m_badge = nullptr;
};

} // namespace ui
