from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from opendbc.car.structs import CarState
from openpilot.common.utils import atomic_write
from tools.scripts.car.analyze_tacoma_route import (
  READY_FOR_LATERAL_CHECKS,
  RELAY_SETTLE_NS,
  analyze_can_frames,
  decode_tacoma_vin,
  load_route_or_log,
)
from tools.scripts.car.collect_tacoma_port_data import (
  TacomaWizardSession,
  capture_can_census,
  run_direct_panda_uds_sweep,
)
from tools.scripts.car.tacoma_eps_codeflash import find_latest_eps_target, run_eps_codeflash_dump

DEFAULT_PORT_DIR = Path("/data/tacoma_port")
DEFAULT_REALDATA_DIR = Path("/data/media/0/realdata")

_SHARED_RUNNER_LOCK = threading.Lock()
_SHARED_RUNNER: TacomaPortRunner | None = None


def get_tacoma_port_runner() -> TacomaPortRunner:
  """Return the process-wide TacomaPortRunner so UI close/reopen keeps active scans and wizard sessions."""
  global _SHARED_RUNNER
  with _SHARED_RUNNER_LOCK:
    if _SHARED_RUNNER is None:
      _SHARED_RUNNER = TacomaPortRunner()
    return _SHARED_RUNNER


def check_can_scan_uds(ui_state: Any) -> tuple[bool, str]:
  """Fail-closed UI guard for active UDS scanning.

  Allows scanning when offroad (where live bus-0 CAN standstill monitoring still
  enforces Park/0 kph before any TX), or when onroad with live, valid, non-MOCK
  carState confirming standstill, Park, and disengaged.
  """
  if getattr(ui_state, "engaged", False):
    return False, "disengage first"
  if ui_state.is_offroad():
    return True, ""

  sm = getattr(ui_state, "sm", None)
  if sm is None:
    return False, "waiting for carState"
  received_fn = getattr(ui_state, "received_since_started", None)
  if callable(received_fn):
    if not received_fn("carParams"):
      return False, "waiting for carParams"
    if not received_fn("carState"):
      return False, "waiting for carState"
  sm_data = getattr(sm, "data", sm)
  cp = sm["carParams"] if "carParams" in sm_data else getattr(ui_state, "CP", None)
  brand = getattr(cp, "brand", "") if cp is not None else ""
  if not brand or brand == "mock":
    return False, "cannot verify Park (MOCK)"
  if not sm.alive.get("carState", False) or not sm.valid.get("carState", False):
    return False, "carState not valid"

  cs = sm["carState"]
  if not (bool(cs.standstill) and abs(float(cs.vEgo)) < 0.1):
    return False, "stop completely first"
  if cs.gearShifter != CarState.GearShifter.park:
    return False, "shift into Park"
  return True, ""


def _format_uds_summary(uds: dict[str, Any]) -> str:
  vin_str = ""
  for v in uds.get("vin", {}).values():
    if isinstance(v, dict) and v.get("vin"):
      vin_str = v["vin"]
      break
  vin_info = decode_tacoma_vin(vin_str) if vin_str else {}
  if vin_info.get("is_tacoma_n400"):
    vin_line = f"VIN: {vin_str} ({vin_info.get('model_year')} {vin_info.get('powertrain')})"
  elif vin_str:
    vin_line = f"VIN: {vin_str}"
  else:
    vin_line = "VIN: not read (check OBD-II)"

  eps_line = "EPS CPU: not read"
  for info in uds.get("eps_cpu_summary", {}).values():
    arch = info.get("architecture", "unknown")
    ids = ",".join(info.get("calibration_ids", []))
    eps_line = f"EPS: {arch.upper()} ({ids})" if ids else f"EPS: {arch.upper()}"
    if arch != "unknown":
      break

  ecus = len(uds.get("ecus", {}))
  dtc_count = sum(len(v) for v in uds.get("dtcs", {}).values() if isinstance(v, list))
  return f"{vin_line}\n{eps_line}\nECUs: {ecus} | DTCs: {dtc_count}"


def _format_codeflash_summary(result: dict[str, Any]) -> str:
  status = result.get("status", "failed").upper()
  coverage = float(result.get("coverage_percent", 0.0))
  words = f"{result.get('unique_words', 0)}/{result.get('expected_words', 0)} words"
  conflicts = int(result.get("conflicts", 0))
  conflict_suffix = f", {conflicts} conflicts" if conflicts else ""
  output = result.get("dump_path") or result.get("run_path") or ""
  output_name = Path(output).name if output else ""
  summary_line = f"{status}: {coverage:.1f}% ({words}{conflict_suffix})"
  if result.get("stock_application_responding") is True:
    return f"{summary_line}\nStock EPS app: responding\n{output_name}" if output_name else f"{summary_line}\nStock EPS app: responding"
  return f"Cycle ignition to restore EPS\n{summary_line}\n{output_name}" if output_name else f"Cycle ignition to restore EPS\n{summary_line}"


def _format_census_summary(census: dict[str, Any]) -> str:
  frames = census.get("frames", [])
  buses = sorted({f["bus"] for f in frames if f.get("bus") in (0, 1, 2)})
  ids_b0 = {f["addr_int"] for f in frames if f.get("bus") == 0}
  ids_b1 = {f["addr_int"] for f in frames if f.get("bus") == 1}
  ids_b2 = {f["addr_int"] for f in frames if f.get("bus") == 2}
  gear = "hybrid 0x127" if 0x127 in ids_b0 else ("gas 0x3BF" if 0x3BF in ids_b0 else "none")
  bsm = "yes" if 0x3F6 in ids_b2 else "no"
  radar = sum(1 for a in range(0x180, 0x186) if a in ids_b1)
  return f"IDs: {len(frames)} on buses {buses}\nGear: {gear} | BSM: {bsm}\nRadar bus1: {radar}/6 | 0x08A bus2: {'yes' if 0x08A in ids_b2 else 'no'}"


def _format_analysis_summary(report: dict[str, Any]) -> str:
  vin = report.get("vin", {})
  vin_txt = f"{vin.get('model_year')} {vin.get('powertrain')}" if vin.get("is_tacoma_n400") else (vin.get("vin") or "unknown")
  eps = report.get("eps_architecture", {})
  eps_arch = eps.get("architecture", "unknown").upper()
  eps_ids = ",".join(eps.get("calibration_ids", []))
  eps_txt = f"{eps_arch} ({eps_ids})" if eps_ids else eps_arch
  checks = report.get("checks", {})
  missing = [k for k in READY_FOR_LATERAL_CHECKS if not checks.get(k)]
  verdict = "READY" if report.get("ready_for_lateral_drive") else f"CAPTURE ONLY ({len(missing)} checks open)"
  return f"{verdict}\nVIN: {vin_txt}\nEPS: {eps_txt}"


def _read_json_safe(path: Path | None) -> dict[str, Any] | None:
  if path is None or not path.is_file():
    return None
  try:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else None
  except (OSError, UnicodeDecodeError, json.JSONDecodeError):
    return None


def _extract_manifest_vin(manifest: dict[str, Any] | None) -> str:
  uds = manifest.get("uds") if isinstance(manifest, dict) else None
  vin_map = uds.get("vin") if isinstance(uds, dict) else None
  if isinstance(vin_map, dict):
    for v in vin_map.values():
      if isinstance(v, dict):
        cand = v.get("vin")
        if isinstance(cand, str) and cand:
          return cand
  return ""


class TacomaPortRunner:
  """Thread-safe controller backing the comma four (mici) and comma 3X (tizi) Tacoma Port UI."""

  def __init__(self, out_dir: Path = DEFAULT_PORT_DIR, realdata_dir: Path = DEFAULT_REALDATA_DIR):
    self._out_dir = out_dir
    self._realdata_dir = realdata_dir
    self._lock = threading.Lock()
    self._worker: threading.Thread | None = None
    self._wizard: TacomaWizardSession | None = None
    self._last_prefix: Path | None = None
    self._status: dict[str, Any] = {
      "busy": False,
      "action": "idle",
      "title": "Tacoma port ready",
      "detail": "Scan ECUs parked or Capture CAN.",
      "error": False,
      "done": False,
      "wizard_running": False,
      "wizard_step_active": False,
      "wizard_step_label": "",
      "wizard_desc": "",
      "wizard_packets": 0,
      "output_path": "",
    }

  def _new_prefix(self) -> Path:
    self._out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime())
    candidate = self._out_dir / f"tacoma_{stamp}"
    if candidate == self._last_prefix or candidate.with_suffix(".can.zst").exists() or candidate.with_suffix(".manifest.json").exists():
      candidate = self._out_dir / f"tacoma_{stamp}_{time.monotonic_ns() % 1000000:06d}"
    self._last_prefix = candidate
    return candidate

  def _session_prefix(self) -> Path:
    self._out_dir.mkdir(parents=True, exist_ok=True)
    if self._last_prefix is None:
      return self._new_prefix()
    return self._last_prefix

  def _merge_manifest(self, updates: dict[str, Any], prefix: Path | None = None) -> Path:
    target_prefix = prefix or self._session_prefix()
    mpath = target_prefix.with_suffix(".manifest.json")
    data = _read_json_safe(mpath) or {}
    data.update(updates)
    data["updated_mono_s"] = round(time.monotonic(), 3)
    with atomic_write(str(mpath), "w", overwrite=True) as f:
      json.dump(data, f, indent=2)
    return mpath

  def _set(self, **kwargs: Any) -> None:
    with self._lock:
      self._status.update(kwargs)

  def snapshot(self) -> dict[str, Any]:
    with self._lock:
      snap = dict(self._status)
      wiz = self._wizard
    if wiz is not None:
      wst = wiz.status()
      snap["wizard_running"] = True
      snap["wizard_step_active"] = wst["active"]
      snap["wizard_step_label"] = f"Step {min(wst['step_idx'] + 1, wst['total'])}/{wst['total']}: {wst['step_id']}"
      snap["wizard_desc"] = wst["desc"]
      snap["wizard_packets"] = wst["packets"]
      if wst["error"]:
        snap["error"] = True
        snap["detail"] = wst["error"]
    return snap

  def _reject_if_idle(self, action: str, title: str, detail: str) -> None:
    with self._lock:
      if self._status["busy"] or self._wizard is not None:
        return
      self._status.update({
        "busy": False,
        "action": action,
        "title": title,
        "detail": detail,
        "error": True,
        "done": False,
        "output_path": "",
      })

  def _start_bg(self, action: str, title: str, detail: str, target) -> bool:
    with self._lock:
      if self._status["busy"] or self._wizard is not None:
        return False
      self._status.update({
        "busy": True,
        "action": action,
        "title": title,
        "detail": detail,
        "error": False,
        "done": False,
        "output_path": "",
      })
      self._worker = threading.Thread(target=target, name=f"tacoma_{action}", daemon=True)
      self._worker.start()
      return True

  def start_uds_scan(
    self,
    *,
    uds_fn=run_direct_panda_uds_sweep,
    can_scan_fn: Callable[[], tuple[bool, str]] | None = None,
    engaged_fn: Callable[[], bool] | None = None,
  ) -> bool:
    if can_scan_fn is not None:
      ok, reason = can_scan_fn()
      if not ok:
        self._reject_if_idle("uds", "ECU scan blocked", reason or "Park and disengage first.")
        return False

    def _run():
      try:
        if can_scan_fn is not None:
          ok, reason = can_scan_fn()
          if not ok:
            raise RuntimeError(reason or "Vehicle not parked or engaged")
        if uds_fn is run_direct_panda_uds_sweep:
          uds = uds_fn(precheck_fn=can_scan_fn, engaged_fn=engaged_fn)
        else:
          uds = uds_fn()
        mpath = self._merge_manifest({"uds": uds}, prefix=self._new_prefix())
        self._set(
          busy=False,
          action="uds",
          title="ECU + EPS scan done",
          detail=_format_uds_summary(uds),
          error=False,
          done=True,
          output_path=str(mpath),
        )
      except Exception as exc:
        self._set(
          busy=False,
          action="uds",
          title="ECU scan failed",
          detail=f"{type(exc).__name__}: {exc}",
          error=True,
          done=False,
          output_path="",
        )

    return self._start_bg(
      "uds",
      "Scanning ECUs + EPS CPU",
      "Leasing Panda briefly for 11-bit P5 and 29-bit P6 UDS + DTCs...",
      _run,
    )

  def start_eps_codeflash_dump(
    self,
    *,
    can_scan_fn: Callable[[], tuple[bool, str]] | None = None,
    engaged_fn: Callable[[], bool] | None = None,
    target_fn=find_latest_eps_target,
    dump_fn=run_eps_codeflash_dump,
  ) -> bool:
    if can_scan_fn is not None:
      ok, reason = can_scan_fn()
      if not ok:
        self._reject_if_idle("codeflash", "CodeFlash dump blocked", reason or "Park and disengage first.")
        return False

    def _run():
      try:
        target = target_fn(self._out_dir)

        def on_progress(status: dict[str, Any]) -> None:
          stage = status.get("stage", "CodeFlash")
          state = status.get("status", "running")
          if "coverage_percent" in status:
            detail = f"{stage}: {status['coverage_percent']:.1f}% ({status.get('unique_words', 0)}/{status.get('expected_words', 0)} words)"
          else:
            detail = f"{stage}: {state}"
          self._set(title="Dumping EPS CodeFlash", detail=detail)

        result = dump_fn(target, self._out_dir, precheck_fn=can_scan_fn, engaged_fn=engaged_fn, progress_cb=on_progress)
        complete = result.get("status") == "complete"
        stock_ok = result.get("stock_application_responding") is True
        conflicts = int(result.get("conflicts", 0))
        if not stock_ok:
          title = "Cycle ignition to restore EPS"
        elif complete:
          title = "EPS CodeFlash dump complete"
        elif conflicts:
          title = "EPS CodeFlash conflict"
        else:
          title = "EPS CodeFlash dump incomplete"
        self._set(
          busy=False,
          action="codeflash",
          title=title,
          detail=_format_codeflash_summary(result),
          error=not (complete and stock_ok),
          done=complete and stock_ok,
          output_path=result.get("dump_path") or result.get("run_path") or "",
        )
      except Exception as exc:
        err_text = f"{type(exc).__name__}: {exc}"
        needs_cycle = "cycle ignition" in err_text.lower()
        title = "Cycle ignition to restore EPS" if needs_cycle else "EPS CodeFlash dump failed"
        detail = f"Cycle ignition to restore EPS\n{err_text}" if needs_cycle else err_text
        exc_result = getattr(exc, "result", None)
        saved_output = ""
        if isinstance(exc_result, dict):
          saved_output = exc_result.get("dump_path") or ""
        self._set(busy=False, action="codeflash", title=title, detail=detail, error=True, done=False, output_path=saved_output)

    return self._start_bg(
      "codeflash",
      "Preparing EPS CodeFlash dump",
      "Verifying scanned identity, Park, Not Ready, and measured diagnostic route...",
      _run,
    )

  def start_can_capture(self, duration_s: float = 10.0, *, census_fn=capture_can_census) -> bool:
    def _run():
      try:
        census = census_fn(duration_s)
        mpath = self._merge_manifest({"census": census}, prefix=self._new_prefix())
        self._set(
          busy=False,
          action="census",
          title="CAN capture saved",
          detail=_format_census_summary(census),
          error=False,
          done=True,
          output_path=str(mpath),
        )
      except Exception as exc:
        self._set(
          busy=False,
          action="census",
          title="CAN capture failed",
          detail=f"{type(exc).__name__}: {exc}",
          error=True,
          done=False,
        )

    return self._start_bg(
      "census",
      f"Capturing CAN ({int(duration_s)}s)",
      "Recording passive CAN and CAN-FD traffic across all buses...",
      _run,
    )

  def start_wizard(self) -> bool:
    with self._lock:
      if self._status["busy"] or self._wizard is not None:
        return False
      self._status["busy"] = True

    wiz: TacomaWizardSession | None = None
    try:
      prefix = self._new_prefix()
      wiz = TacomaWizardSession(prefix)
      wiz.start()
      wst = wiz.status()
      with self._lock:
        self._wizard = wiz
        self._status.update({
          "busy": False,
          "action": "wizard",
          "title": f"Guided capture 1/{wst['total']}",
          "detail": wst["desc"],
          "error": False,
          "done": False,
          "wizard_running": True,
          "output_path": str(wiz.can_path),
        })
      return True
    except Exception as exc:
      if wiz is not None:
        try:
          wiz.stop(timeout_s=1.0)
        except Exception:
          pass
      self._set(
        busy=False,
        title="Wizard failed",
        detail=f"{type(exc).__name__}: {exc}",
        error=True,
        done=False,
        wizard_running=False,
      )
      return False

  def wizard_toggle_step(self) -> None:
    with self._lock:
      wiz = self._wizard
    if wiz is None:
      return
    try:
      has_more = wiz.toggle_step()
    except Exception as exc:
      self._set(title="Wizard step error", detail=f"{type(exc).__name__}: {exc}", error=True)
      return
    if not has_more:
      self.wizard_finish()
      return
    wst = wiz.status()
    phase = "RECORDING" if wst["active"] else "NEXT"
    self._set(
      title=f"{phase} {wst['step_idx'] + 1}/{wst['total']}: {wst['step_id']}",
      detail=wst["error"] or wst["desc"],
      error=bool(wst["error"]),
    )

  def wizard_skip_step(self) -> None:
    with self._lock:
      wiz = self._wizard
    if wiz is None:
      return
    try:
      has_more = wiz.skip_step()
    except Exception as exc:
      self._set(title="Wizard step error", detail=f"{type(exc).__name__}: {exc}", error=True)
      return
    if not has_more:
      self.wizard_finish()
      return
    wst = wiz.status()
    self._set(
      title=f"NEXT {wst['step_idx'] + 1}/{wst['total']}: {wst['step_id']}",
      detail=wst["error"] or wst["desc"],
      error=bool(wst["error"]),
    )

  def wizard_finish(self, *, block: bool = False) -> None:
    with self._lock:
      wiz = self._wizard
      if wiz is None:
        return
      self._wizard = None
      self._status.update({
        "busy": True,
        "action": "wizard",
        "title": "Saving guided capture...",
        "detail": "Flushing compressed CAN and pandaStates stream...",
        "error": False,
        "done": False,
        "wizard_running": False,
        "wizard_step_active": False,
      })

    def _finish():
      try:
        can_path, packets, err = wiz.stop()
        if err:
          self._set(
            busy=False,
            action="wizard",
            title="Guided capture error",
            detail=err,
            error=True,
            done=False,
            wizard_running=False,
            wizard_step_active=False,
            output_path=str(can_path),
          )
        elif packets == 0:
          self._set(
            busy=False,
            action="wizard",
            title="No CAN frames recorded",
            detail=f"0 CAN frames received ({can_path.name}). Check harness connection and ignition.",
            error=True,
            done=False,
            wizard_running=False,
            wizard_step_active=False,
            output_path=str(can_path),
          )
        else:
          self._set(
            busy=False,
            action="wizard",
            title="Guided capture saved",
            detail=f"Saved {packets} CAN frames to {can_path.name}. Tap Analyze to inspect.",
            error=False,
            done=True,
            wizard_running=False,
            wizard_step_active=False,
            output_path=str(can_path),
          )
      except Exception as exc:
        self._set(
          busy=False,
          action="wizard",
          title="Guided capture error",
          detail=f"{type(exc).__name__}: {exc}",
          error=True,
          done=False,
          wizard_running=False,
          wizard_step_active=False,
        )

    if block:
      _finish()
    else:
      t = threading.Thread(target=_finish, name="tacoma_wizard_finish", daemon=True)
      with self._lock:
        self._worker = t
      t.start()

  def _find_latest_target(self) -> tuple[str | None, Path | None]:
    """Return ('log'|'manifest', path) for the single newest capture across port dir and realdata."""
    candidates: list[tuple[float, str, Path]] = []
    if self._out_dir.is_dir():
      for p in self._out_dir.glob("*.can.zst"):
        try:
          candidates.append((p.stat().st_mtime, "log", p))
        except OSError:
          pass
      for p in self._out_dir.glob("*.manifest.json"):
        # If this manifest is the exact sibling of an existing .can.zst, let the .can.zst represent the pair
        sibling_can = p.with_name(p.name.removesuffix(".manifest.json") + ".can.zst")
        if sibling_can.is_file():
          continue
        try:
          candidates.append((p.stat().st_mtime, "manifest", p))
        except OSError:
          pass
    if self._realdata_dir.is_dir():
      for p in self._realdata_dir.glob("*/rlog.zst"):
        try:
          candidates.append((p.stat().st_mtime, "log", p))
        except OSError:
          pass
    if not candidates:
      return None, None
    candidates.sort(key=lambda item: item[0], reverse=True)
    _, kind, path = candidates[0]
    return kind, path

  def start_analyze(self) -> bool:
    def _run():
      try:
        kind, target_path = self._find_latest_target()
        if kind is None or target_path is None:
          self._set(
            busy=False,
            action="analyze",
            title="Nothing captured yet",
            detail="Run Scan ECUs, Capture CAN, or Guided Capture first.",
            error=True,
            done=False,
          )
          return

        if kind == "log":
          frames, car_vin, car_fw, relay_intervals, companion, relay_malfunction = load_route_or_log(str(target_path))
          if not car_vin:
            car_vin = _extract_manifest_vin(companion)
          report = analyze_can_frames(
            frames,
            car_vin=car_vin,
            car_fw=car_fw,
            relay_open_intervals=relay_intervals,
            relay_settle_ns=RELAY_SETTLE_NS,
            relay_malfunction_seen=relay_malfunction,
            manifest=companion,
          )
          if target_path.name == "rlog.zst":
            out_name = f"{target_path.parent.name}.analysis.json"
          else:
            out_name = target_path.name.removesuffix(".can.zst") + ".analysis.json"
        else:
          manifest_data = _read_json_safe(target_path)
          if manifest_data is None:
            raise ValueError(f"Unreadable manifest: {target_path.name}")
          car_vin = _extract_manifest_vin(manifest_data)
          report = analyze_can_frames([], car_vin=car_vin, manifest=manifest_data)
          out_name = target_path.name.removesuffix(".manifest.json") + ".analysis.json"

        self._out_dir.mkdir(parents=True, exist_ok=True)
        out_path = self._out_dir / out_name
        with atomic_write(str(out_path), "w", overwrite=True) as f:
          json.dump(report, f, indent=2)

        self._set(
          busy=False,
          action="analyze",
          title="Analysis complete",
          detail=_format_analysis_summary(report),
          error=False,
          done=True,
          output_path=str(out_path),
        )
      except Exception as exc:
        self._set(
          busy=False,
          action="analyze",
          title="Analysis failed",
          detail=f"{type(exc).__name__}: {exc}",
          error=True,
          done=False,
        )

    return self._start_bg(
      "analyze",
      "Analyzing capture",
      "Checking VIN, EPS CPU architecture, signals, and relay state...",
      _run,
    )

  def close(self) -> None:
    """UI detach hook: intentionally keeps active background scans and guided captures alive."""
    return
