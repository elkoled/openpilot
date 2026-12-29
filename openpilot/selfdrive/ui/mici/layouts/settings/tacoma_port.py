from __future__ import annotations

from openpilot.selfdrive.ui.mici.widgets.button import BigButton, GreyBigButton
from openpilot.selfdrive.ui.mici.widgets.dialog import BigConfirmationCircleButton
from openpilot.selfdrive.ui.tacoma_port_runner import (
  TacomaPortRunner,
  check_can_scan_uds,
  get_tacoma_port_runner,
)
from openpilot.selfdrive.ui.ui_state import device, ui_state
from openpilot.system.ui.lib.application import gui_app
from openpilot.system.ui.widgets.scroller import NavScroller

_tacoma_port_active = False


def tacoma_port_active() -> bool:
  return _tacoma_port_active


class TacomaCodeflashConfirmPage(NavScroller):
  def __init__(self, on_confirm):
    super().__init__()
    accept = BigConfirmationCircleButton(
      "dump EPS\ncodeflash",
      gui_app.texture("icons_mici/setup/warning.png", 64, 64),
      lambda: self.dismiss(on_confirm),
    )
    self._scroller.add_widgets([
      GreyBigButton("EPS CodeFlash dump", "bench research only", gui_app.texture("icons_mici/setup/warning.png", 64, 64)),
      GreyBigButton("", "Own bench setup only. Park, standstill, Not Ready, disengaged."),
      GreyBigButton("", "Enters EPS bootloader and uploads the 4 KiB collector payload."),
      GreyBigButton("", "Cycle ignition afterward if stock EPS does not resume."),
      accept,
    ])


class TacomaPortPage(NavScroller):
  """Native comma-four touchscreen page for one-tap Tacoma capture, UDS/EPS scan, and analysis."""

  def __init__(self, runner: TacomaPortRunner | None = None):
    super().__init__()
    self._runner = runner or get_tacoma_port_runner()
    self._was_busy = False

    self._status_card = GreyBigButton("tacoma port", "Scan ECUs parked or Capture CAN.")
    self._uds_btn = BigButton("scan ECUs + EPS", "UDS + EPS CPU + DTCs")
    self._uds_btn.set_click_callback(self._on_uds)
    self._codeflash_btn = BigButton("dump EPS codeflash", "Not Ready only")
    self._codeflash_btn.set_click_callback(self._on_codeflash)
    self._can_btn = BigButton("capture CAN", "10s CAN + FD census")
    self._can_btn.set_click_callback(self._on_can)
    self._wizard_btn = BigButton("guided capture", "step bookmarks")
    self._wizard_btn.set_click_callback(self._on_wizard_primary)
    self._wizard_skip_btn = BigButton("skip step", "next step")
    self._wizard_skip_btn.set_click_callback(self._runner.wizard_skip_step)
    self._wizard_stop_btn = BigButton("finish & save", "save .can.zst")
    self._wizard_stop_btn.set_click_callback(self._runner.wizard_finish)
    self._analyze_btn = BigButton("analyze latest", "VIN, EPS, readiness")
    self._analyze_btn.set_click_callback(self._on_analyze)
    self._close_btn = BigButton("close", "swipe down")
    self._close_btn.set_click_callback(self.dismiss)

    self._wizard_skip_btn.set_visible(False)
    self._wizard_stop_btn.set_visible(False)

    self._scroller.add_widgets([
      self._status_card,
      self._uds_btn,
      self._codeflash_btn,
      self._can_btn,
      self._wizard_btn,
      self._wizard_skip_btn,
      self._wizard_stop_btn,
      self._analyze_btn,
      self._close_btn,
    ])

  def show_event(self):
    global _tacoma_port_active
    super().show_event()
    _tacoma_port_active = True
    device.set_override_interactive_timeout(1500)

  def hide_event(self):
    global _tacoma_port_active
    _tacoma_port_active = False
    device.set_override_interactive_timeout(None)
    # Keep active guided capture or background scan alive when transitioning to onroad view
    super().hide_event()

  def _can_scan_uds(self) -> tuple[bool, str]:
    return check_can_scan_uds(ui_state)

  def _on_uds(self):
    self._runner.start_uds_scan(can_scan_fn=self._can_scan_uds, engaged_fn=lambda: bool(ui_state.engaged))

  def _on_codeflash(self):
    gui_app.push_widget(TacomaCodeflashConfirmPage(self._start_codeflash))

  def _scroll_to_status(self):
    scroller = getattr(self, "_scroller", None)
    if scroller is not None:
      scroller.scroll_to(scroller.scroll_panel.get_offset(), smooth=True)

  def _start_codeflash(self):
    started = self._runner.start_eps_codeflash_dump(can_scan_fn=self._can_scan_uds, engaged_fn=lambda: bool(ui_state.engaged))
    if started:
      self._scroll_to_status()

  def _on_can(self):
    self._runner.start_can_capture(10.0)

  def _on_wizard_primary(self):
    snap = self._runner.snapshot()
    if snap["wizard_running"]:
      self._runner.wizard_toggle_step()
    else:
      self._runner.start_wizard()

  def _on_analyze(self):
    self._runner.start_analyze()

  def _update_state(self):
    super()._update_state()
    snap = self._runner.snapshot()
    busy = snap["busy"]
    if self._was_busy and not busy and (snap["error"] or snap["action"] == "codeflash"):
      self._scroll_to_status()
    self._was_busy = busy
    wiz = snap["wizard_running"]
    can_scan, scan_reason = self._can_scan_uds()

    self._status_card.set_text(snap["title"])
    self._status_card.set_value(snap["detail"])

    self._uds_btn.set_enabled(not busy and not wiz and can_scan)
    self._uds_btn.set_value(
      scan_reason if not can_scan else ("scanning..." if busy and snap["action"] == "uds" else "UDS + EPS CPU + DTCs")
    )

    self._codeflash_btn.set_enabled(not busy and not wiz and can_scan)
    self._codeflash_btn.set_value(
      scan_reason if not can_scan else ("dumping..." if busy and snap["action"] == "codeflash" else "Not Ready only")
    )

    self._can_btn.set_enabled(not busy and not wiz)
    self._can_btn.set_value("capturing..." if busy and snap["action"] == "census" else "10s CAN + FD census")

    self._wizard_btn.set_enabled(not busy)
    if wiz:
      self._wizard_btn.set_text("end step" if snap["wizard_step_active"] else "start step")
      self._wizard_btn.set_value(f"{snap['wizard_step_label']} ({snap['wizard_packets']} pkts)")
    else:
      self._wizard_btn.set_text("guided capture")
      self._wizard_btn.set_value("step bookmarks")

    self._wizard_skip_btn.set_visible(wiz)
    self._wizard_stop_btn.set_visible(wiz)
    self._analyze_btn.set_enabled(not busy and not wiz)
    self._analyze_btn.set_value("analyzing..." if busy and snap["action"] == "analyze" else "VIN, EPS, readiness")
