from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from openpilot.common.utils import atomic_write
from tools.scripts.car.analyze_tacoma_route import (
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

DEFAULT_PORT_DIR = Path("/data/tacoma_port")
DEFAULT_REALDATA_DIR = Path("/data/media/0/realdata")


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
  missing = [k for k in (
    "relay_open_verified",
    "relay_isolated_08a_on_bus2_only",
    "eps_status_030_32b_on_bus0",
    "steer_angle_025_32b_on_bus0",
    "decoded_valid_gear_seen",
    "stock_lta_seen",
    "signer_responding",
  ) if not checks.get(k)]
  verdict = "READY" if report.get("ready_for_lateral_drive") else f"CAPTURE ONLY ({len(missing)} checks open)"
  return f"{verdict}\nVIN: {vin_txt}\nEPS: {eps_txt}"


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

  def _session_prefix(self) -> Path:
    self._out_dir.mkdir(parents=True, exist_ok=True)
    if self._last_prefix is None:
      stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime())
      self._last_prefix = self._out_dir / f"tacoma_{stamp}"
    return self._last_prefix

  def _merge_manifest(self, updates: dict[str, Any]) -> Path:
    prefix = self._session_prefix()
    mpath = prefix.with_suffix(".manifest.json")
    data: dict[str, Any] = {}
    if mpath.is_file():
      try:
        data = json.loads(mpath.read_text(encoding="utf-8"))
      except (OSError, json.JSONDecodeError):
        data = {}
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
      })
      self._worker = threading.Thread(target=target, name=f"tacoma_{action}", daemon=True)
      self._worker.start()
      return True

  def start_uds_scan(self, *, uds_fn=run_direct_panda_uds_sweep) -> bool:
    def _run():
      try:
        uds = uds_fn()
        mpath = self._merge_manifest({"uds": uds})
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
        )

    return self._start_bg(
      "uds",
      "Scanning ECUs + EPS CPU",
      "Leasing Panda briefly for 11-bit P5 and 29-bit P6 UDS + DTCs...",
      _run,
    )

  def start_can_capture(self, duration_s: float = 10.0, *, census_fn=capture_can_census) -> bool:
    def _run():
      try:
        census = census_fn(duration_s)
        mpath = self._merge_manifest({"census": census})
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
      # Start a fresh timestamped prefix for each guided capture
      stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime())
      self._out_dir.mkdir(parents=True, exist_ok=True)
      self._last_prefix = self._out_dir / f"tacoma_{stamp}"
      wiz = TacomaWizardSession(self._last_prefix)
      self._wizard = wiz
    try:
      wiz.start()
      wst = wiz.status()
      self._set(
        busy=False,
        action="wizard",
        title=f"Guided capture 1/{wst['total']}",
        detail=wst["desc"],
        error=False,
        done=False,
        wizard_running=True,
        output_path=str(wiz.can_path),
      )
      return True
    except Exception as exc:
      with self._lock:
        self._wizard = None
      self._set(title="Wizard failed", detail=f"{type(exc).__name__}: {exc}", error=True, done=False, wizard_running=False)
      return False

  def wizard_toggle_step(self) -> None:
    with self._lock:
      wiz = self._wizard
    if wiz is None:
      return
    has_more = wiz.toggle_step()
    if not has_more:
      self.wizard_finish()
      return
    wst = wiz.status()
    phase = "RECORDING" if wst["active"] else "NEXT"
    self._set(
      title=f"{phase} {wst['step_idx'] + 1}/{wst['total']}: {wst['step_id']}",
      detail=wst["desc"],
    )

  def wizard_skip_step(self) -> None:
    with self._lock:
      wiz = self._wizard
    if wiz is None:
      return
    has_more = wiz.skip_step()
    if not has_more:
      self.wizard_finish()
      return
    wst = wiz.status()
    self._set(
      title=f"NEXT {wst['step_idx'] + 1}/{wst['total']}: {wst['step_id']}",
      detail=wst["desc"],
    )

  def wizard_finish(self) -> None:
    with self._lock:
      wiz = self._wizard
      self._wizard = None
    if wiz is None:
      return
    can_path, packets = wiz.stop()
    self._set(
      busy=False,
      action="wizard",
      title="Guided capture saved",
      detail=f"Saved {packets} CAN batches to {can_path.name}. Tap Analyze to inspect.",
      error=False,
      done=True,
      wizard_running=False,
      wizard_step_active=False,
      output_path=str(can_path),
    )

  def _find_latest_log_and_manifest(self) -> tuple[Path | None, Path | None]:
    can_files = sorted(self._out_dir.glob("*.can.zst"), key=lambda p: p.stat().st_mtime, reverse=True) if self._out_dir.is_dir() else []
    manifests = sorted(self._out_dir.glob("*.manifest.json"), key=lambda p: p.stat().st_mtime, reverse=True) if self._out_dir.is_dir() else []
    log_path = can_files[0] if can_files else None
    if log_path is None and self._realdata_dir.is_dir():
      rlogs = sorted(self._realdata_dir.glob("*/rlog.zst"), key=lambda p: p.stat().st_mtime, reverse=True)
      if rlogs:
        log_path = rlogs[0]
    manifest_path = manifests[0] if manifests else None
    return log_path, manifest_path

  def start_analyze(self) -> bool:
    def _run():
      try:
        log_path, manifest_path = self._find_latest_log_and_manifest()
        if log_path is None and manifest_path is None:
          self._set(
            busy=False,
            action="analyze",
            title="Nothing captured yet",
            detail="Run Scan ECUs, Capture CAN, or Guided Capture first.",
            error=True,
            done=False,
          )
          return

        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path is not None else None
        if log_path is not None:
          frames, car_vin, car_fw, relay_intervals, companion, relay_malfunction = load_route_or_log(str(log_path))
          eff_manifest = companion or manifest_data
          if not car_vin and eff_manifest:
            for v in eff_manifest.get("uds", {}).get("vin", {}).values():
              if isinstance(v, dict) and v.get("vin"):
                car_vin = v["vin"]
                break
          report = analyze_can_frames(
            frames,
            car_vin=car_vin,
            car_fw=car_fw,
            relay_open_intervals=relay_intervals,
            relay_settle_ns=RELAY_SETTLE_NS,
            relay_malfunction_seen=relay_malfunction,
            manifest=eff_manifest,
          )
          out_path = log_path.with_suffix(".analysis.json")
        else:
          assert manifest_path is not None and manifest_data is not None
          car_vin = ""
          for v in manifest_data.get("uds", {}).get("vin", {}).values():
            if isinstance(v, dict) and v.get("vin"):
              car_vin = v["vin"]
              break
          report = analyze_can_frames([], car_vin=car_vin, manifest=manifest_data)
          out_path = manifest_path.with_suffix(".analysis.json")

        self._out_dir.mkdir(parents=True, exist_ok=True)
        out_path = self._out_dir / out_path.name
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
    if self._wizard is not None:
      self.wizard_finish()
