"""Colour themes for the desktop GUI: Qt style sheet and matching Matplotlib style."""

from __future__ import annotations

from dataclasses import dataclass

from matplotlib import rcParams
from PySide6.QtCore import QSettings
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication


@dataclass(frozen=True)
class Theme:
    name: str
    window: str
    surface: str
    surface2: str
    border: str
    text: str
    muted: str
    accent: str
    accent_text: str
    accent_soft: str
    success: str
    warning: str
    danger: str
    grid: str
    series: tuple[str, ...]
    skills: tuple[str, ...]


THEMES: dict[str, Theme] = {
    "Light": Theme(
        "Light", window="#f4f6f9", surface="#ffffff", surface2="#eef1f5", border="#d8dde5",
        text="#1b2230", muted="#5f6b7d", accent="#1f4e8c", accent_text="#ffffff",
        accent_soft="#dce6f2", success="#1e7b4b", warning="#a3620a", danger="#b03a2e",
        grid="#e7eaef", series=("#257de0", "#f47230", "#00a884", "#7b5cc4"),
        skills=("#c9daf0", "#f6d3c2", "#cfebdd", "#e6daf0", "#f3e7b5", "#d7e3e8"),
    ),
    "Dark": Theme(
        "Dark", window="#121418", surface="#1b1e24", surface2="#242832", border="#333945",
        text="#e7e9ee", muted="#9aa3b2", accent="#6ea8ff", accent_text="#0b1220",
        accent_soft="#1e2d47", success="#45c486", warning="#e4a447", danger="#f2766b",
        grid="#2a2f39", series=("#5aa2f5", "#ff8f4d", "#2fd6a7", "#b392f0"),
        skills=("#2c4a78", "#7a4630", "#2d6a52", "#5b4680", "#6e6024", "#3e5966"),
    ),
    "Midnight": Theme(
        "Midnight", window="#0d1b2a", surface="#13263a", surface2="#1b3149", border="#2a4561",
        text="#e3ecf5", muted="#8fa6bf", accent="#38c6b4", accent_text="#06201c",
        accent_soft="#173f4a", success="#4ccf8f", warning="#f0b35a", danger="#ff7a6e",
        grid="#1f3650", series=("#38c6b4", "#ffb454", "#7aa7ff", "#f27aa7"),
        skills=("#1f4f6b", "#6b4a2a", "#1f5f52", "#4e3f73", "#5f5a26", "#2f4f5c"),
    ),
}
_current = THEMES["Light"]


def current() -> Theme:
    return _current


def saved_theme_name() -> str:
    name = str(QSettings().value("appearance/theme", "Light"))
    return name if name in THEMES else "Light"


def _style_sheet(t: Theme) -> str:
    return f"""
    QWidget {{ color: {t.text}; font-size: 13px; }}
    QMainWindow, QWidget#root {{ background: {t.window}; }}
    QLabel#title {{ font-size: 24px; font-weight: 700; color: {t.text}; }}
    QLabel#subtitle, QLabel#muted {{ color: {t.muted}; }}
    QLabel#sectionTitle {{ font-size: 13px; font-weight: 700; color: {t.text}; }}
    QGroupBox {{ background: {t.surface}; border: 1px solid {t.border}; border-radius: 10px;
                 margin-top: 14px; padding: 14px 12px 10px 12px; font-weight: 600; }}
    QGroupBox::title {{ subcontrol-origin: margin; left: 12px; padding: 0 6px; color: {t.accent}; }}
    QFrame#card {{ background: {t.surface}; border: 1px solid {t.border}; border-radius: 10px; }}
    QLabel#kpiValue {{ font-size: 24px; font-weight: 700; color: {t.text}; }}
    QLabel#kpiLabel {{ color: {t.muted}; font-size: 12px; }}
    QLabel#badge {{ background: {t.accent_soft}; color: {t.accent}; border-radius: 9px; padding: 3px 10px;
                    font-weight: 600; }}
    QLabel#badgeOk {{ background: {t.accent_soft}; color: {t.success}; border-radius: 9px; padding: 3px 10px;
                      font-weight: 600; }}
    QLineEdit, QComboBox, QDoubleSpinBox, QSpinBox {{ background: {t.surface2}; border: 1px solid {t.border};
        border-radius: 6px; padding: 5px 8px; selection-background-color: {t.accent}; }}
    QLineEdit:focus, QComboBox:focus, QDoubleSpinBox:focus {{ border: 1px solid {t.accent}; }}
    QLineEdit:disabled, QComboBox:disabled {{ color: {t.muted}; }}
    QComboBox QAbstractItemView {{ background: {t.surface}; border: 1px solid {t.border};
        selection-background-color: {t.accent_soft}; selection-color: {t.text}; }}
    QPushButton {{ background: {t.surface2}; border: 1px solid {t.border}; border-radius: 7px;
                   padding: 6px 14px; }}
    QPushButton:hover {{ border: 1px solid {t.accent}; }}
    QPushButton:disabled {{ color: {t.muted}; }}
    QPushButton#primary {{ background: {t.accent}; color: {t.accent_text}; border: 1px solid {t.accent};
                           font-weight: 700; padding: 7px 18px; }}
    QPushButton#primary:disabled {{ background: {t.border}; border-color: {t.border}; color: {t.muted}; }}
    QToolButton {{ border: none; color: {t.accent}; font-weight: 600; padding: 4px 2px; }}
    QTabWidget::pane {{ border: 1px solid {t.border}; border-radius: 10px; background: {t.surface}; top: -1px; }}
    QTabBar::tab {{ background: transparent; color: {t.muted}; padding: 7px 14px; margin-right: 4px;
                    border-top-left-radius: 7px; border-top-right-radius: 7px; }}
    QTabBar::tab:selected {{ background: {t.surface}; color: {t.accent}; font-weight: 700;
                             border: 1px solid {t.border}; border-bottom: 2px solid {t.accent}; }}
    QTabBar::tab:hover:!selected {{ color: {t.text}; }}
    QTableView {{ background: {t.surface}; alternate-background-color: {t.surface2}; gridline-color: {t.grid};
                  border: none; selection-background-color: {t.accent_soft}; selection-color: {t.text}; }}
    QHeaderView::section {{ background: {t.surface2}; color: {t.muted}; border: none;
                            border-bottom: 1px solid {t.border}; padding: 5px 8px; font-weight: 600; }}
    QPlainTextEdit {{ background: {t.surface}; border: none; font-family: "Menlo", "DejaVu Sans Mono", monospace;
                      font-size: 12px; }}
    QProgressBar {{ background: {t.surface2}; border: 1px solid {t.border}; border-radius: 6px; height: 10px;
                    text-align: center; color: {t.muted}; }}
    QProgressBar::chunk {{ background: {t.accent}; border-radius: 6px; }}
    QSplitter::handle {{ background: {t.window}; }}
    QScrollBar:vertical {{ background: transparent; width: 10px; }}
    QScrollBar::handle:vertical {{ background: {t.border}; border-radius: 5px; min-height: 30px; }}
    QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
    QCheckBox, QRadioButton {{ spacing: 7px; }}
    QToolBar {{ background: transparent; border: none; }}
    """


def apply_theme(name: str, app: QApplication | None = None) -> Theme:
    """Apply a theme to the application and to new Matplotlib figures, and remember it."""

    global _current
    _current = THEMES.get(name, THEMES["Light"])
    t = _current
    app = app or QApplication.instance()
    if app is not None:
        app.setStyle("Fusion")
        palette = QPalette()
        for role, color in (
            (QPalette.ColorRole.Window, t.window), (QPalette.ColorRole.Base, t.surface),
            (QPalette.ColorRole.AlternateBase, t.surface2), (QPalette.ColorRole.Text, t.text),
            (QPalette.ColorRole.WindowText, t.text), (QPalette.ColorRole.Button, t.surface2),
            (QPalette.ColorRole.ButtonText, t.text), (QPalette.ColorRole.Highlight, t.accent),
            (QPalette.ColorRole.HighlightedText, t.accent_text), (QPalette.ColorRole.ToolTipBase, t.surface),
            (QPalette.ColorRole.ToolTipText, t.text), (QPalette.ColorRole.PlaceholderText, t.muted),
        ):
            palette.setColor(role, QColor(color))
        app.setPalette(palette)
        app.setStyleSheet(_style_sheet(t))
    rcParams.update({
        "figure.facecolor": t.surface, "axes.facecolor": t.surface, "savefig.facecolor": t.surface,
        "axes.edgecolor": t.border, "axes.labelcolor": t.text, "text.color": t.text,
        "xtick.color": t.muted, "ytick.color": t.muted, "grid.color": t.grid,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
        "figure.dpi": 100, "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "legend.frameon": False,
        "axes.prop_cycle": __import__("cycler").cycler(color=list(t.series)),
    })
    QSettings().setValue("appearance/theme", t.name)
    return t
