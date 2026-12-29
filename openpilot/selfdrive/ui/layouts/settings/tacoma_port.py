from __future__ import annotations

import raylib_nb as rl

from openpilot.selfdrive.ui.tacoma_port_runner import (
  TacomaPortRunner,
  check_can_scan_uds,
  get_tacoma_port_runner,
)
from openpilot.selfdrive.ui.ui_state import device, ui_state
from openpilot.system.ui.lib.application import FontWeight, gui_app
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.lib.wrap_text import wrap_text
from openpilot.system.ui.widgets import DialogResult, Widget
from openpilot.system.ui.widgets.button import Button, ButtonStyle
from openpilot.system.ui.widgets.confirm_dialog import ConfirmDialog

BACKGROUND = rl.Color(20, 20, 20, 255)
PANEL = rl.Color(34, 34, 34, 255)
MUTED = rl.Color(170, 170, 170, 255)
ACCENT = rl.Color(70, 91, 234, 255)
SUCCESS = rl.Color(51, 171, 76, 255)
ERROR = rl.Color(226, 44, 44, 255)


class TacomaPortDialog(Widget):
  """Comma-3X touchscreen dialog for one-tap Tacoma capture, UDS/EPS scan, and analysis."""

  def __init__(self, runner: TacomaPortRunner | None = None):
    super().__init__()
    self._runner = runner or get_tacoma_port_runner()
    self._status = self._runner.snapshot()
    self._scan_reason = ""

    self._uds_btn = self._child(Button("SCAN ECUs + EPS CPU", click_callback=self._on_uds, font_size=36, button_style=ButtonStyle.PRIMARY, border_radius=24))
    self._codeflash_btn = self._child(
      Button("DUMP EPS CODEFLASH", click_callback=self._on_codeflash, font_size=36, button_style=ButtonStyle.DANGER, border_radius=24)
    )
    self._can_btn = self._child(Button("CAPTURE CAN (10s)", click_callback=self._on_can, font_size=36, button_style=ButtonStyle.NORMAL, border_radius=24))
    self._wizard_btn = self._child(Button("GUIDED CAPTURE", click_callback=self._on_wizard, font_size=36, button_style=ButtonStyle.NORMAL, border_radius=24))
    self._analyze_btn = self._child(Button("ANALYZE LATEST", click_callback=self._on_analyze, font_size=36, button_style=ButtonStyle.NORMAL, border_radius=24))
    self._skip_btn = self._child(
      Button("SKIP STEP", click_callback=self._runner.wizard_skip_step, font_size=34, button_style=ButtonStyle.NORMAL, border_radius=24)
    )
    self._finish_btn = self._child(
      Button("FINISH & SAVE", click_callback=self._runner.wizard_finish, font_size=34, button_style=ButtonStyle.PRIMARY, border_radius=24)
    )
    self._close_btn = self._child(Button("CLOSE", click_callback=gui_app.pop_widget, font_size=36, button_style=ButtonStyle.DANGER, border_radius=24))

  def show_event(self):
    super().show_event()
    device.set_override_interactive_timeout(1500)

  def hide_event(self):
    # Keep active guided capture or background scan alive when closing the dialog
    device.set_override_interactive_timeout(None)
    super().hide_event()

  def _can_scan_uds(self) -> tuple[bool, str]:
    return check_can_scan_uds(ui_state)

  def _on_uds(self):
    self._runner.start_uds_scan(can_scan_fn=self._can_scan_uds, engaged_fn=lambda: bool(ui_state.engaged))

  def _on_codeflash(self):
    text = (
      "<p><b>Dump EPS CodeFlash on your own bench setup?</b></p>" +
      "<p>Requires Park, standstill, Not Ready to Drive, and disengaged. " +
      "Enters the EPS bootloader and uploads the 4 KiB collector payload. " +
      "Cycle ignition afterward if stock EPS does not resume.</p>"
    )
    dialog = ConfirmDialog(text, "Dump CodeFlash", rich=True, callback=self._on_codeflash_confirmed)
    gui_app.push_widget(dialog)

  def _on_codeflash_confirmed(self, result: DialogResult):
    if result == DialogResult.CONFIRM:
      self._runner.start_eps_codeflash_dump(can_scan_fn=self._can_scan_uds, engaged_fn=lambda: bool(ui_state.engaged))

  def _on_can(self):
    self._runner.start_can_capture(10.0)

  def _on_wizard(self):
    if self._status["wizard_running"]:
      self._runner.wizard_toggle_step()
    else:
      self._runner.start_wizard()

  def _on_analyze(self):
    self._runner.start_analyze()

  def _update_state(self):
    self._status = self._runner.snapshot()
    busy = self._status["busy"]
    wiz = self._status["wizard_running"]
    can_scan, scan_reason = self._can_scan_uds()
    self._scan_reason = "" if can_scan else scan_reason

    self._uds_btn.set_enabled(not busy and not wiz and can_scan)
    self._codeflash_btn.set_enabled(not busy and not wiz and can_scan)
    self._can_btn.set_enabled(not busy and not wiz)
    self._wizard_btn.set_enabled(not busy)
    self._wizard_btn.set_text("END STEP" if wiz and self._status["wizard_step_active"] else ("START STEP" if wiz else "GUIDED CAPTURE"))
    self._analyze_btn.set_enabled(not busy and not wiz)

  @staticmethod
  def _draw_wrapped(font: rl.Font, text: str, x: float, y: float, width: int, size: int, color: rl.Color, max_lines: int) -> float:
    out_lines: list[str] = []
    for para in text.splitlines():
      out_lines.extend(wrap_text(font, para, size, width) or [""])
    if len(out_lines) > max_lines:
      out_lines = out_lines[:max_lines]
      out_lines[-1] = out_lines[-1].rstrip(".") + "..."
    joined = "\n".join(out_lines)
    rl.draw_text_ex(font, joined, rl.Vector2(x, y), size, 0, color)
    return measure_text_cached(font, joined, size).y

  def _render(self, rect: rl.Rectangle):
    rl.draw_rectangle_rec(rect, BACKGROUND)
    status = self._status
    title_font = gui_app.font(FontWeight.BOLD)
    body_font = gui_app.font(FontWeight.NORMAL)
    accent = ERROR if status["error"] else SUCCESS if status["done"] else ACCENT

    margin = 72
    w = rect.width - 2 * margin
    y = rect.y + 48

    rl.draw_text_ex(title_font, "Tacoma Port Capture", rl.Vector2(rect.x + margin, y), 56, 0, rl.WHITE)
    if self._scan_reason:
      reason_text = f"UDS/Dump locked: {self._scan_reason}"
      reason_size = measure_text_cached(body_font, reason_text, 30)
      rl.draw_text_ex(body_font, reason_text, rl.Vector2(rect.x + margin + w - reason_size.x, y + 18), 30, 0, MUTED)
    y += 74

    panel_h = 260
    panel = rl.Rectangle(rect.x + margin, y, w, panel_h)
    rl.draw_rectangle_rounded(panel, 0.08, 12, PANEL)
    rl.draw_text_ex(title_font, status["title"], rl.Vector2(panel.x + 28, panel.y + 22), 40, 0, accent)
    self._draw_wrapped(body_font, status["detail"], panel.x + 28, panel.y + 82, int(w - 56), 34, rl.WHITE, 4)
    if status["output_path"]:
      rl.draw_text_ex(body_font, status["output_path"], rl.Vector2(panel.x + 28, panel.y + panel_h - 44), 26, 0, MUTED)

    y += panel_h + 36
    gap = 24
    btn_h = 110
    col_w = (w - gap) / 2

    self._uds_btn.render(rl.Rectangle(rect.x + margin, y, col_w, btn_h))
    self._can_btn.render(rl.Rectangle(rect.x + margin + col_w + gap, y, col_w, btn_h))
    y += btn_h + gap

    self._codeflash_btn.render(rl.Rectangle(rect.x + margin, y, col_w, btn_h))
    self._wizard_btn.render(rl.Rectangle(rect.x + margin + col_w + gap, y, col_w, btn_h))
    y += btn_h + gap

    self._analyze_btn.render(rl.Rectangle(rect.x + margin, y, col_w, btn_h))
    if not status["wizard_running"]:
      self._close_btn.render(rl.Rectangle(rect.x + margin + col_w + gap, y, col_w, btn_h))
    y += btn_h + gap

    if status["wizard_running"]:
      tri_w = (w - 2 * gap) / 3
      self._skip_btn.render(rl.Rectangle(rect.x + margin, y, tri_w, btn_h))
      self._finish_btn.render(rl.Rectangle(rect.x + margin + tri_w + gap, y, tri_w, btn_h))
      self._close_btn.render(rl.Rectangle(rect.x + margin + 2 * (tri_w + gap), y, tri_w, btn_h))
