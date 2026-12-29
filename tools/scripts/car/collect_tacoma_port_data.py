#!/usr/bin/env python3
"""Collect Tacoma TSS 3.0 UDS firmware, DTCs, per-bus CAN census, and guided bookmarks."""
import argparse
import contextlib
import fcntl
import json
import os
import select
import subprocess
import sys
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import zstandard as zstd

import openpilot.cereal.messaging as messaging
from opendbc.can import CANParser
from opendbc.car.can_definitions import CanData
from opendbc.car.ecu_addrs import get_all_ecu_addrs
from opendbc.car.fw_query_definitions import StdQueries
from opendbc.car.isotp_parallel_query import IsoTpParallelQuery
from opendbc.car.structs import CarParams
from opendbc.car.uds import FUNCTIONAL_ADDRS, get_dtc_num_as_str, get_dtc_status_names
from opendbc.car.vin import VIN_UNKNOWN, get_vin, is_valid_vin
from openpilot.common.params import Params
from openpilot.common.utils import atomic_write
from openpilot.selfdrive.car.card import can_comm_callbacks
from openpilot.selfdrive.pandad.pandad import (
  DIRECT_PANDA_LEASE_PATH,
  DIRECT_PANDA_LEASE_READY_PATH,
  DIRECT_PANDA_LEASE_SIGNAL,
)
from openpilot.system.hardware.hardwared import TACOMA_SCAN_OFFROAD_HOLD_PATH
from tools.scripts.car.analyze_tacoma_route import classify_eps_f181

DIRECT_PANDA_LEASE_LOCK_PATH = Path("/tmp/openpilot-pandad-direct-lease.lock")
BUS0_STANDSTILL_SNIFF_S = 1.2
BUS0_WHEEL_SPEED_STALE_S = 2.0
BUS0_GEAR_STALE_S = 3.0
MAX_PARKED_WHEEL_SPEED_KPH = 0.5


class VehicleNotParkedError(RuntimeError):
  """Raised when live bus-0 CAN shows movement, missing Park/speed, or non-Park gear during UDS scanning."""


class _Bus0StandstillGuard:
  """Fail-closed, latched wire monitor using Toyota TSS3 bus-0 wheel speed and gear packets."""

  def __init__(self, is_safe_fn: Callable[[], tuple[bool, str]] | None = None, *, require_bus0_park: bool = True):
    self._is_safe_fn = is_safe_fn
    self._require_bus0_park = require_bus0_park
    self._cp = CANParser(
      "toyota_tss3_pt_generated",
      [("WHEEL_SPEEDS", 0), ("GEAR_PACKET", 0), ("GEAR_PACKET_HYBRID", 0)],
      bus=0,
    )
    self._aborted_reason: str | None = None
    self._ws_seen_parked = False
    self._gear_seen_park = False
    self._last_ws_mono: float | None = None
    self._last_gear_mono: float | None = None

  def _abort(self, reason: str) -> None:
    if self._aborted_reason is None:
      self._aborted_reason = reason
    raise VehicleNotParkedError(self._aborted_reason)

  def check_aborted(self) -> None:
    if self._aborted_reason is not None:
      raise VehicleNotParkedError(self._aborted_reason)

  def check_external(self) -> None:
    self.check_aborted()
    if self._is_safe_fn is not None:
      ok, reason = self._is_safe_fn()
      if not ok:
        self._abort(f"UDS scan blocked: {reason}")
    if self._require_bus0_park:
      now = time.monotonic()
      if self._last_ws_mono is not None and now - self._last_ws_mono > BUS0_WHEEL_SPEED_STALE_S:
        self._abort("Bus-0 wheel speed signal went stale - UDS scan aborted")
      if self._last_gear_mono is not None and now - self._last_gear_mono > BUS0_GEAR_STALE_S:
        self._abort("Bus-0 Park gear signal went stale - UDS scan aborted")

  def require_initial_confirmation(self) -> None:
    self.check_external()
    if self._require_bus0_park and not (self._ws_seen_parked and self._gear_seen_park):
      missing = []
      if not self._ws_seen_parked:
        missing.append("WHEEL_SPEEDS (0x0AA)")
      if not self._gear_seen_park:
        missing.append("Park gear (0x3BF/0x127)")
      self._abort("Could not confirm 0 kph + Park on bus 0 before UDS scan (missing " + ", ".join(missing) + ")")

  def check_frames(self, raw_frames: list[tuple[int, bytes, int]]) -> None:
    self.check_external()
    bus0 = [(addr, bytes(dat), src) for addr, dat, src in raw_frames if src == 0 and addr in (0x0AA, 0x3BF, 0x127)]
    if not bus0:
      return
    now = time.monotonic()
    updated = self._cp.update([(int(now * 1e9), bus0)])

    if 0x0AA in updated:
      ws_all = self._cp.vl_all["WHEEL_SPEEDS"]
      faults = (
        list(ws_all["WHEEL_SPEED_FL_FAULT"]) + list(ws_all["WHEEL_SPEED_FR_FAULT"]) +
        list(ws_all["WHEEL_SPEED_RL_FAULT"]) + list(ws_all["WHEEL_SPEED_RR_FAULT"])
      )
      if any(int(f) != 0 for f in faults):
        self._abort("Wheel speed fault bit set on bus 0 - UDS scan aborted")
      speeds = (
        list(ws_all["WHEEL_SPEED_FL"]) + list(ws_all["WHEEL_SPEED_FR"]) +
        list(ws_all["WHEEL_SPEED_RL"]) + list(ws_all["WHEEL_SPEED_RR"])
      )
      max_kph = max((abs(v) for v in speeds), default=0.0)
      if max_kph > MAX_PARKED_WHEEL_SPEED_KPH:
        self._abort(f"Vehicle moving ({max_kph:.1f} kph) - UDS scan aborted")
      self._ws_seen_parked = True
      self._last_ws_mono = now

    if 0x3BF in updated:
      for g in self._cp.vl_all["GEAR_PACKET"]["GEAR"]:
        gear = int(g)
        if gear != 128:
          self._abort(f"Vehicle not in Park (0x3BF gear={gear}) - UDS scan aborted")
      self._gear_seen_park = True
      self._last_gear_mono = now

    if 0x127 in updated:
      for g in self._cp.vl_all["GEAR_PACKET_HYBRID"]["GEAR"]:
        gear = int(g)
        if gear != 0:
          self._abort(f"Vehicle not in Park (0x127 gear={gear}) - UDS scan aborted")
      self._gear_seen_park = True
      self._last_gear_mono = now

EXT_DIAG_REQUEST = b'\x10\x03'
EXT_DIAG_RESPONSE = b'\x50\x03'
READ_DTC_REQUEST = b'\x19\x02\xff'
READ_DTC_RESPONSE = b'\x59\x02'

# 11-bit P5 and 29-bit P6 Toyota diagnostic addresses for MY 2024-2027 Tacoma
TACOMA_ECUS: dict[str, tuple[int, int | None]] = {
  "engine_700": (0x700, None),
  "engine_7e0": (0x7e0, None),
  "transmission_701": (0x701, None),
  "transmission_7e1": (0x7e1, None),
  "hybrid_7d2": (0x7d2, None),
  "hybrid_7e2": (0x7e2, None),
  "eps_p5": (0x7a1, None),
  "abs_p5": (0x7b0, None),
  "abs2_booster_p5": (0x730, None),
  "fwd_camera_p5": (0x792, None),
  "fwd_camera_sub": (0x750, 0x6d),
  "fwd_radar_sub": (0x750, 0x0f),
  "cgw_sub": (0x750, 0x5f),
  "epb_sub": (0x750, 0x2c),
  "srs_780": (0x780, None),
  "meter_7c0": (0x7c0, None),
  "hvac_7c4": (0x7c4, None),
  "eps_p6_29bit": (0x18da13f1, None),
  "engine_p6_29bit": (0x18da10f1, None),
  "abs_p6_29bit": (0x18da0bf1, None),
  "booster_p6_29bit": (0x18da0cf1, None),
  "meter_p6_29bit": (0x18da17f1, None),
  "radar_p6_29bit": (0x18da70f1, None),
  "adcu_p6_29bit": (0x18da75f1, None),
}

UDS_DIDS: dict[str, tuple[bytes, bytes]] = {
  "F181_app_sw": (b'\x22\xf1\x81', b'\x62\xf1\x81'),
  "F187_part_num": (b'\x22\xf1\x87', b'\x62\xf1\x87'),
  "F189_sw_ver": (b'\x22\xf1\x89', b'\x62\xf1\x89'),
  "F191_hw_num": (b'\x22\xf1\x91', b'\x62\xf1\x91'),
  "F1A0_hw_assembly": (b'\x22\xf1\xa0', b'\x62\xf1\xa0'),
  "F190_vin": (b'\x22\xf1\x90', b'\x62\xf1\x90'),
}

# Reference Camry TSS3 CAN IDs (DLC matches toyota_tss3_pt.dbc)
CAMRY_TSS3_REF: dict[int, tuple[int, int, str]] = {
  0x025: (0, 32, "STEER_ANGLE_SENSOR"),
  0x030: (0, 32, "EPS_STATUS"),
  0x081: (0, 32, "CONTROL_RESULT"),
  0x08A: (2, 32, "CONTROL_REQUEST"),
  0x0AA: (0, 8, "WHEEL_SPEEDS"),
  0x0FE: (0, 32, "CRUISE_BUTTONS"),
  0x101: (0, 8, "BRAKE_MODULE"),
  0x116: (0, 8, "GAS_PEDAL"),
  0x127: (0, 8, "GEAR_PACKET_HYBRID"),
  0x180: (1, 64, "RADAR_TRACK_0"),
  0x24D: (0, 8, "CRUISE_BUTTONS_ICE_CANDIDATE"),
  0x251: (2, 8, "CRUISE_DISPLAY"),
  0x27C: (2, 8, "CRUISE_STATUS"),
  0x2E5: (0, 8, "SEATBELT_STATUS"),
  0x3B7: (0, 8, "ESP_CONTROL"),
  0x3BF: (0, 8, "GEAR_PACKET_ICE"),
  0x3F6: (2, 8, "BSM"),
  0x412: (2, 8, "LKAS_HUD"),
  0x51E: (0, 8, "READY_STATUS"),
  0x5AE: (2, 32, "PCS_HUD"),
  0x610: (0, 8, "BODY_CONTROL_STATE_2"),
  0x614: (0, 8, "BLINKERS_STATE"),
  0x620: (0, 8, "BODY_CONTROL_STATE"),
  0x622: (0, 8, "LIGHT_STALK"),
}

TACOMA_WIZARD_STEPS: list[tuple[str, str]] = [
  ("baseline_parked", "Leave all controls untouched in Park for 10 seconds."),
  ("gears_all", "Cycle P -> R -> N -> D -> S (if 8AT) or R -> N -> 1 -> 2 (if 6MT), hold each 5 seconds."),
  ("brake_epb_hold", "Press brake, toggle EPB, toggle Brake Hold (if equipped), hold each 5 seconds."),
  ("doors_seatbelt", "Open/close driver door and unlatch/latch driver seatbelt."),
  ("blinkers_lights", "Left blinker 5 flashes, right blinker 5 flashes, hazards, auto high beam toggle."),
  ("cruise_buttons", "Press MAIN, SET, RES, CANCEL, distance gap, and LTA toggle 3 times each."),
  ("drive_modes_tow", "Cycle drive modes, Tow/Haul, and Trailer Backup Guide if equipped."),
  ("drivetrain_4wd", "Only if safe per manual: toggle 4H / stabilizer disconnect if equipped."),
  ("low_speed_circles", "Drive slow constant-radius circles / figure-8 both ways for steerRatio."),
  ("highway_stock_lta", "Engage stock DRCC + LTA on straight and curved road, test override, cancel, resume."),
]


def card_is_running() -> bool:
  res = subprocess.run(["pgrep", "-f", "selfdrive.car.card"], capture_output=True, check=False)
  return res.returncode == 0


def _matching_pids(pattern: str) -> list[int]:
  res = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True, check=False)
  if res.returncode != 0:
    return []
  pids = []
  for tok in res.stdout.split():
    try:
      pid = int(tok)
      if pid != os.getpid():
        pids.append(pid)
    except ValueError:
      pass
  return pids


def _existing_live_lease(path: Path) -> str | None:
  try:
    raw = path.read_text(encoding="utf-8").strip()
    pid_text, token = raw.split(" ", 1)
    if not token:
      return None
    pid = int(pid_text)
    os.kill(pid, 0)
    try:
      stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
      rp = stat.rfind(")")
      if rp != -1 and stat[rp + 2:rp + 3] in ("Z", "X", "x"):
        return None
    except FileNotFoundError:
      return None
    return raw
  except PermissionError:
    # Another UID owns the lease file or live PID; fail closed
    return "foreign-permission-denied"
  except (FileNotFoundError, ProcessLookupError, ValueError, OSError, UnicodeDecodeError):
    return None


@contextlib.contextmanager
def direct_panda_lease(timeout_s: float = 5.0, offroad_wait_s: float = 6.0):
  """Cooperatively pause card/pandad and yield an exclusive Python Panda handle."""
  from panda import Panda

  lease = f"{os.getpid()} tacoma-port-{os.getpid()}-{time.monotonic_ns()}"
  lock_fd = os.open(str(DIRECT_PANDA_LEASE_LOCK_PATH), os.O_CREAT | os.O_RDWR, 0o666)
  try:
    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
  except BlockingIOError:
    os.close(lock_fd)
    raise RuntimeError("Another Tacoma scan already holds the direct Panda lease.") from None

  hold_written = False
  lease_written = False
  panda = None
  primary_exc: BaseException | None = None
  try:
    existing = _existing_live_lease(DIRECT_PANDA_LEASE_PATH)
    if existing is not None:
      raise RuntimeError("Another process already holds the direct Panda lease.")

    wrapper_pids = _matching_pids("openpilot.selfdrive.pandad.pandad")
    native_pids = _matching_pids(r"(^|/)pandad$")
    if native_pids and not wrapper_pids:
      raise RuntimeError("Native pandad is running without its managed wrapper. Stop pandad before direct UDS scan.")

    # Always hold openpilot offroad during a direct Panda lease so card cannot run or start mid-scan
    with atomic_write(str(TACOMA_SCAN_OFFROAD_HOLD_PATH), "w", overwrite=True) as f:
      f.write(lease + "\n")
    hold_written = True
    if card_is_running():
      deadline = time.monotonic() + offroad_wait_s
      while card_is_running() and time.monotonic() < deadline:
        time.sleep(0.1)
      if card_is_running():
        raise RuntimeError("Timed out waiting for card to go offroad before direct Panda lease.")

    # Re-check lease ownership right before claiming in case a foreign lease arrived during offroad wait
    existing = _existing_live_lease(DIRECT_PANDA_LEASE_PATH)
    if existing is not None:
      raise RuntimeError("Another process already holds the direct Panda lease.")

    wrapper_pids = _matching_pids("openpilot.selfdrive.pandad.pandad")
    native_pids = _matching_pids(r"(^|/)pandad$")
    if native_pids and not wrapper_pids:
      raise RuntimeError("Native pandad is running without its managed wrapper. Stop pandad before direct UDS scan.")

    if wrapper_pids:
      with atomic_write(str(DIRECT_PANDA_LEASE_PATH), "w", overwrite=True) as f:
        f.write(lease + "\n")
      lease_written = True
      for pid in wrapper_pids:
        try:
          os.kill(pid, DIRECT_PANDA_LEASE_SIGNAL)
        except ProcessLookupError:
          pass
      deadline = time.monotonic() + timeout_s
      granted = False
      while time.monotonic() < deadline:
        try:
          if DIRECT_PANDA_LEASE_READY_PATH.read_text(encoding="utf-8").strip() == lease:
            granted = True
            break
        except FileNotFoundError:
          pass
        time.sleep(0.02)
      if not granted:
        raise RuntimeError("Timed out waiting for pandad to grant direct Panda lease.")

    if not Panda.wait_for_panda(None, timeout=3):
      raise RuntimeError("No Panda detected on USB or SPI.")
    panda = Panda(cli=False)
    yield panda
  except BaseException as exc:
    primary_exc = exc
    raise
  finally:
    cleanup_errors: list[str] = []
    try:
      if panda is not None:
        for step_name, fn in (
          ("set_obd(False)", lambda: panda.set_obd(False)),
          ("set_safety_mode(noOutput)", lambda: panda.set_safety_mode(CarParams.SafetyModel.noOutput)),
          ("close()", lambda: panda.close()),
        ):
          try:
            fn()
          except Exception as exc:
            cleanup_errors.append(f"{step_name}: {type(exc).__name__}: {exc}")
      if lease_written:
        try:
          if DIRECT_PANDA_LEASE_PATH.read_text(encoding="utf-8").strip() == lease:
            DIRECT_PANDA_LEASE_PATH.unlink(missing_ok=True)
        except FileNotFoundError:
          pass
        except (OSError, UnicodeDecodeError) as exc:
          cleanup_errors.append(f"lease unlink: {type(exc).__name__}: {exc}")
        # Give pandad a brief moment to see the release before lifting the offroad hold
        release_deadline = time.monotonic() + 1.0
        while time.monotonic() < release_deadline:
          try:
            if DIRECT_PANDA_LEASE_READY_PATH.read_text(encoding="utf-8").strip() != lease:
              break
          except FileNotFoundError:
            break
          except (OSError, UnicodeDecodeError) as exc:
            cleanup_errors.append(f"lease ready check: {type(exc).__name__}: {exc}")
            break
          time.sleep(0.02)
      if hold_written:
        try:
          if TACOMA_SCAN_OFFROAD_HOLD_PATH.read_text(encoding="utf-8").strip() == lease:
            TACOMA_SCAN_OFFROAD_HOLD_PATH.unlink(missing_ok=True)
        except FileNotFoundError:
          pass
        except (OSError, UnicodeDecodeError) as exc:
          cleanup_errors.append(f"hold unlink: {type(exc).__name__}: {exc}")
    finally:
      try:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
      except OSError as exc:
        cleanup_errors.append(f"lock unlock: {type(exc).__name__}: {exc}")
      try:
        os.close(lock_fd)
      except OSError as exc:
        cleanup_errors.append(f"lock close: {type(exc).__name__}: {exc}")
    if cleanup_errors:
      detail = ", ".join(cleanup_errors)
      if primary_exc is None:
        raise RuntimeError("Panda restore failed after scan: " + detail)
      raise RuntimeError(f"{type(primary_exc).__name__}: {primary_exc} (Panda restore failed: {detail})") from primary_exc


def run_direct_panda_uds_sweep(
  timeout_s: float = 5.0,
  precheck_fn: Callable[[], tuple[bool, str]] | None = None,
  engaged_fn: Callable[[], bool] | None = None,
  require_bus0_park: bool = True,
) -> dict:
  """Run the full 11-bit P5 + 29-bit P6 UDS, EPS CPU, and DTC sweep using a direct Panda lease."""
  if precheck_fn is not None:
    ok, reason = precheck_fn()
    if not ok:
      raise VehicleNotParkedError(f"UDS scan blocked: {reason}")

  def _not_engaged() -> tuple[bool, str]:
    if engaged_fn is not None and engaged_fn():
      return False, "openpilot engaged"
    return True, ""

  guard = _Bus0StandstillGuard(
    is_safe_fn=_not_engaged if engaged_fn is not None else None,
    require_bus0_park=require_bus0_park,
  )
  with direct_panda_lease(timeout_s=timeout_s) as panda:
    for bus in range(3):
      panda.set_canfd_auto(bus, False)

    pending_rx: list[tuple[int, bytes, int]] = []

    def _poll_panda_rx() -> list[tuple[int, bytes, int]]:
      guard.check_external()
      raw = panda.can_recv()
      if raw:
        guard.check_frames(raw)
        pending_rx.extend(raw)
      return raw

    # Passive standstill and Park confirmation before sending any diagnostic frame
    panda.can_clear(0xFFFF)
    sniff_end = time.monotonic() + BUS0_STANDSTILL_SNIFF_S
    while time.monotonic() < sniff_end:
      guard.check_frames(panda.can_recv())
      time.sleep(0.01)
    guard.require_initial_confirmation()

    def can_recv(wait_for_one: bool = False) -> list[list[CanData]]:
      guard.check_external()
      if pending_rx:
        batch = list(pending_rx)
        pending_rx.clear()
        return [[CanData(addr, bytes(dat), src) for addr, dat, src in batch]]
      if wait_for_one:
        deadline = time.monotonic() + 0.05
        while time.monotonic() < deadline:
          _poll_panda_rx()
          if pending_rx:
            batch = list(pending_rx)
            pending_rx.clear()
            return [[CanData(addr, bytes(dat), src) for addr, dat, src in batch]]
          time.sleep(0.002)
        return []
      _poll_panda_rx()
      if pending_rx:
        batch = list(pending_rx)
        pending_rx.clear()
        return [[CanData(addr, bytes(dat), src) for addr, dat, src in batch]]
      return []

    def can_send(msgs: list[CanData]) -> None:
      _poll_panda_rx()
      # Chunk large UDS discovery bursts with a generous SPI timeout so STM32H7 TX FIFOs never NACK
      frames = [(m.address, m.dat, m.src) for m in msgs]
      for i in range(0, len(frames), 8):
        _poll_panda_rx()
        panda.can_send_many(frames[i:i + 8], fd=False, timeout=500)
        if i + 8 < len(frames):
          time.sleep(0.002)

    def set_obd(enabled: bool) -> bool:
      guard.check_frames(panda.can_recv())
      pending_rx.clear()
      panda.set_safety_mode(CarParams.SafetyModel.elm327, 0 if enabled else 1)
      panda.set_obd(enabled)
      panda.can_clear(0xFFFF)
      return True

    result = query_uds_sweep(can_recv, can_send, set_obd)
    guard.check_aborted()
    return result


class BoundedObdMux:
  """Set ELM327 OBD mux state and verify via pandaStates.safetyParam (0=muxed, 1=unmuxed)."""

  def __init__(self, params: Params, initial_enabled: bool, timeout_s: float = 3.0):
    self.params = params
    self.timeout_s = timeout_s
    self.current: bool | None = initial_enabled
    self.ps_sock = messaging.sub_sock("pandaStates", timeout=100)

  def set(self, enabled: bool) -> bool:
    if self.current is enabled:
      return True
    expected_param = 0 if enabled else 1
    self.params.put_bool("ObdMultiplexingChanged", False)
    self.params.put_bool("ObdMultiplexingEnabled", enabled)
    t0 = time.monotonic()
    while time.monotonic() - t0 < self.timeout_s:
      msg = messaging.recv_one(self.ps_sock)
      if msg is not None and len(msg.pandaStates) > 0:
        ps = msg.pandaStates[0]
        if str(ps.safetyModel) == "elm327" and int(ps.safetyParam) == expected_param:
          self.current = enabled
          return True
    self.current = None
    return False


def wait_for_elm327(params: Params, timeout_s: float = 8.0) -> tuple[bool, str, bool]:
  # Request an onroad cycle (with card stopped) so pandad resets safety_configured_ and enters elm327
  ps_sock = messaging.sub_sock("pandaStates", timeout=200)
  msg = messaging.recv_one(ps_sock)
  if msg is not None and len(msg.pandaStates) > 0 and str(msg.pandaStates[0].safetyModel) == "elm327":
    return True, "elm327", int(msg.pandaStates[0].safetyParam) == 0

  params.remove("FirmwareQueryDone")
  params.put_bool("OnroadCycleRequested", True)

  last_model = "none"
  t0 = time.monotonic()
  while time.monotonic() - t0 < timeout_s:
    msg = messaging.recv_one(ps_sock)
    if msg is not None and len(msg.pandaStates) > 0:
      ps = msg.pandaStates[0]
      last_model = str(ps.safetyModel)
      if last_model == "elm327":
        return True, last_model, int(ps.safetyParam) == 0
  return False, last_model, False


def prompt_manifest() -> dict[str, str]:
  fields = [
    ("model_year", "Model year (2024/2025/2026/2027)"),
    ("powertrain", "Powertrain (gas_8at / hybrid_8at / gas_6mt)"),
    ("cab_bed", "Cab & bed (xtracab_6ft / dcsb_5ft / dclb_6ft)"),
    ("trim", "Trim (SR / SR5 / TRD Sport / TRD Off-Road / Limited / TRD Pro / Trailhunter)"),
    ("tires_lift", "Tires / suspension (stock or describe lift/tire size)"),
    ("bsm", "Blind Spot Monitor fitted? (yes / no)"),
    ("tow_pkg", "Factory trailer brake controller / tow pkg? (yes / no)"),
    ("ekdss", "Stabilizer disconnect (SDM / E-KDSS)? (yes / no)"),
  ]
  manifest: dict[str, str] = {}
  print("\n--- Tacoma Vehicle Manifest ---")
  for key, label in fields:
    manifest[key] = input(f"{label}: ").strip()
  return manifest


def partition_query_batches(addrs: list[tuple[int, int | None]]) -> list[list[tuple[int, int | None]]]:
  """Batch non-subaddressed ECUs in parallel and query sub-addressed ECUs (0x750) sequentially."""
  parallel = [a for a in addrs if a[1] is None]
  sequential = [[a] for a in addrs if a[1] is not None]
  return ([parallel] if parallel else []) + sequential


def _tx_addr_from_discovered_rx(rx_addr: int) -> int | None:
  # get_all_ecu_addrs discovers 11-bit ECUs (29-bit P6 targets are queried explicitly via TACOMA_ECUS)
  if rx_addr < 0x800 and rx_addr - 8 not in FUNCTIONAL_ADDRS:
    return rx_addr - 8
  return None


def query_uds_sweep(can_recv, can_send, set_obd) -> dict:
  results: dict[str, dict | list] = {
    "vin": {},
    "ecus": {},
    "discovered_ecus": [],
    "dtcs": {},
    "eps_cpu_summary": {},
    "obd_mux_ack": {},
    "skipped": [],
  }

  try:
    for obd in (False, True):
      ack = set_obd(obd)
      results["obd_mux_ack"][f"vin_obd_{int(obd)}"] = ack
      if not ack:
        results["skipped"].append(f"vin_obd_{int(obd)}")
        continue
      try:
        vin_addr, vin_bus, vin_str = get_vin(can_recv, can_send, (0, 1), timeout=0.3)
        if vin_str and vin_str != VIN_UNKNOWN and is_valid_vin(vin_str):
          results["vin"][f"obd_{int(obd)}"] = {"addr": hex(vin_addr), "bus": vin_bus, "vin": vin_str}
      except Exception as e:
        results["vin"][f"obd_{int(obd)}_err"] = str(e)

    addrs_by_name = list(TACOMA_ECUS.items())
    unique_addrs = list({v for _, v in addrs_by_name})
    name_for_addr = {v: k for k, v in addrs_by_name}

    # Query bus 0 (obd=False), bus 1 (obd=False for private radar path), and bus 1 (obd=True for OBD-II)
    for bus, obd in ((0, False), (1, False), (1, True)):
      ack = set_obd(obd)
      results["obd_mux_ack"][f"bus{bus}_obd_{int(obd)}"] = ack
      if not ack:
        results["skipped"].append(f"bus{bus}_obd_{int(obd)}")
        continue

      bus_addrs = list(unique_addrs)
      if (bus, obd) in ((0, False), (1, True)):
        for rx_addr, _, _ in get_all_ecu_addrs(can_recv, can_send, bus, timeout=0.5):
          results["discovered_ecus"].append({"rx_addr": hex(rx_addr), "bus": bus, "obd_mux": obd})
          tx_addr = _tx_addr_from_discovered_rx(rx_addr)
          if tx_addr is not None and (tx_addr, None) not in bus_addrs:
            bus_addrs.append((tx_addr, None))

      addr_batches = partition_query_batches(bus_addrs)
      for did_name, (req, resp) in UDS_DIDS.items():
        for batch in addr_batches:
          q = IsoTpParallelQuery(
            can_send, can_recv, bus, batch,
            [StdQueries.TESTER_PRESENT_REQUEST, StdQueries.DEFAULT_DIAGNOSTIC_REQUEST, StdQueries.EXTENDED_DIAGNOSTIC_REQUEST, req],
            [StdQueries.TESTER_PRESENT_RESPONSE, b'\x50\x01', b'\x50\x03', resp],
            functional_addrs=[],
          )
          found = q.get_data(0.3)
          for addr_tuple, payload in found.items():
            ecu_name = name_for_addr.get(addr_tuple, f"{hex(addr_tuple[0])}_{addr_tuple[1]}")
            rec_key = f"{ecu_name}_bus{bus}_obd{int(obd)}"
            entry = results["ecus"].setdefault(rec_key, {
              "ecu": ecu_name,
              "addr": hex(addr_tuple[0]),
              "subaddr": addr_tuple[1],
              "bus": bus,
              "obd_mux": obd,
              "dids": {},
            })
            entry["dids"][did_name] = {
              "hex": payload.hex(),
              "ascii": payload.decode("ascii", errors="replace"),
            }
            if ecu_name in ("eps_p5", "eps_p6_29bit") and did_name == "F181_app_sw":
              results["eps_cpu_summary"][rec_key] = classify_eps_f181(payload)

      for batch in addr_batches:
        q_dtc = IsoTpParallelQuery(
          can_send, can_recv, bus, batch,
          [EXT_DIAG_REQUEST, READ_DTC_REQUEST],
          [EXT_DIAG_RESPONSE, READ_DTC_RESPONSE],
          functional_addrs=[],
        )
        for addr_tuple, payload in q_dtc.get_data(0.4).items():
          ecu_name = name_for_addr.get(addr_tuple, f"{hex(addr_tuple[0])}_{addr_tuple[1]}")
          dtcs = []
          if len(payload) >= 1:
            body = payload[1:]
            for i in range(0, len(body) - 3, 4):
              code = get_dtc_num_as_str(body[i:i + 3])
              status = get_dtc_status_names(body[i + 3])
              dtcs.append({"code": code, "status": status})
          results["dtcs"][f"{ecu_name}_bus{bus}_obd{int(obd)}"] = dtcs
  finally:
    set_obd(False)
  return results


def capture_can_census(duration_s: float = 10.0) -> dict:
  can_sock = messaging.sub_sock("can", conflate=False)
  stats: dict[tuple[int, int], dict] = {}
  t0 = time.monotonic()
  while time.monotonic() - t0 < duration_s:
    for msg in messaging.drain_sock(can_sock):
      for frame in msg.can:
        key = (frame.src, frame.address)
        entry = stats.get(key)
        if entry is None:
          stats[key] = {"count": 1, "lens": {len(frame.dat)}, "sample": frame.dat.hex()}
        else:
          entry["count"] += 1
          entry["lens"].add(len(frame.dat))
    time.sleep(0.01)

  elapsed = max(time.monotonic() - t0, 1e-3)
  census = []
  by_bus: dict[int, set[int]] = defaultdict(set)
  for (bus, addr), st in sorted(stats.items()):
    by_bus[bus].add(addr)
    lens = sorted(st["lens"])
    census.append({
      "bus": bus,
      "addr": hex(addr),
      "addr_int": addr,
      "lens": lens,
      "fd_inferred_from_len": any(n > 8 for n in lens),
      "hz": round(st["count"] / elapsed, 1),
      "sample": st["sample"],
    })

  camry_diff = []
  for addr, (exp_bus, exp_len, name) in sorted(CAMRY_TSS3_REF.items()):
    seen = [c for c in census if c["addr_int"] == addr and c["bus"] in (0, 1, 2)]
    camry_diff.append({
      "addr": hex(addr),
      "name": name,
      "expected_bus": exp_bus,
      "expected_len": exp_len,
      "observed": [{"bus": c["bus"], "lens": c["lens"], "hz": c["hz"]} for c in seen],
    })

  return {"duration_s": round(elapsed, 2), "frames": census, "camry_diff": camry_diff}


class TacomaWizardSession:
  """Background CAN + pandaStates recorder with step-by-step touchscreen or CLI bookmarks."""

  def __init__(self, out_prefix: Path):
    self.out_prefix = out_prefix
    self.can_path = out_prefix.with_suffix(".can.zst")
    self.events_path = out_prefix.with_suffix(".events.jsonl")
    self._lock = threading.Lock()
    self._stop_event = threading.Event()
    self._thread: threading.Thread | None = None
    self._ev_file = None
    self._step_idx = 0
    self._step_active = False
    self._last_mono = 0
    self._can_packets = 0
    self._error: str | None = None

  def start(self) -> None:
    self.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    self._ev_file = open(self.events_path, "w", encoding="utf-8")
    self._thread = threading.Thread(target=self._pump_loop, name="tacoma_wizard", daemon=True)
    self._thread.start()

  def _pump_loop(self) -> None:
    try:
      can_sock = messaging.sub_sock("can", conflate=False)
      ps_sock = messaging.sub_sock("pandaStates", conflate=False)
      compressor = zstd.ZstdCompressor()
      with open(self.can_path, "wb") as raw_f, compressor.stream_writer(raw_f) as can_f:
        while not self._stop_event.is_set():
          got = False
          for raw in messaging.drain_sock_raw(ps_sock):
            can_f.write(raw)
            got = True
          for raw in messaging.drain_sock_raw(can_sock):
            can_f.write(raw)
            evt = messaging.log_from_bytes(raw)
            n_frames = len(evt.can)
            with self._lock:
              self._last_mono = evt.logMonoTime
              if n_frames > 0:
                self._can_packets += n_frames
            got = True
          if not got:
            time.sleep(0.01)
    except Exception as exc:
      with self._lock:
        self._error = f"{type(exc).__name__}: {exc}"

  def _write_event(self, payload: dict) -> None:
    if self._ev_file is not None:
      try:
        self._ev_file.write(json.dumps(payload) + "\n")
        self._ev_file.flush()
      except OSError as exc:
        self._error = f"{type(exc).__name__}: {exc}"

  def toggle_step(self) -> bool:
    """Start current step or end it and advance. Returns False when all steps are done."""
    with self._lock:
      if self._step_idx >= len(TACOMA_WIZARD_STEPS):
        return False
      step_id, _ = TACOMA_WIZARD_STEPS[self._step_idx]
      mono = self._last_mono
      if not self._step_active:
        self._step_active = True
        self._write_event({"step": step_id, "phase": "start", "logMonoTime": mono, "monoS": time.monotonic()})
        return True
      self._step_active = False
      self._write_event({"step": step_id, "phase": "end", "logMonoTime": mono, "monoS": time.monotonic()})
      self._step_idx += 1
      return self._step_idx < len(TACOMA_WIZARD_STEPS)

  def skip_step(self) -> bool:
    with self._lock:
      if self._step_idx >= len(TACOMA_WIZARD_STEPS):
        return False
      step_id, _ = TACOMA_WIZARD_STEPS[self._step_idx]
      self._step_active = False
      self._write_event({"step": step_id, "phase": "skip", "logMonoTime": self._last_mono, "monoS": time.monotonic()})
      self._step_idx += 1
      return self._step_idx < len(TACOMA_WIZARD_STEPS)

  def stop(self, timeout_s: float = 5.0) -> tuple[Path, int, str | None]:
    self._stop_event.set()
    timed_out = False
    if self._thread is not None:
      self._thread.join(timeout=timeout_s)
      if self._thread.is_alive():
        timed_out = True
      else:
        self._thread = None
    with self._lock:
      if self._step_active and self._step_idx < len(TACOMA_WIZARD_STEPS):
        step_id, _ = TACOMA_WIZARD_STEPS[self._step_idx]
        self._write_event({"step": step_id, "phase": "end", "logMonoTime": self._last_mono, "monoS": time.monotonic()})
        self._step_active = False
      if self._ev_file is not None:
        try:
          self._ev_file.close()
        except OSError as exc:
          self._error = self._error or f"{type(exc).__name__}: {exc}"
        finally:
          self._ev_file = None
      if timed_out and not self._error:
        self._error = "Wizard recorder did not stop before timeout"
      return self.can_path, self._can_packets, self._error

  def status(self) -> dict:
    with self._lock:
      idx = self._step_idx
      total = len(TACOMA_WIZARD_STEPS)
      step_id, desc = TACOMA_WIZARD_STEPS[idx] if idx < total else ("done", "All steps completed.")
      return {
        "step_idx": idx,
        "total": total,
        "step_id": step_id,
        "desc": desc,
        "active": self._step_active,
        "packets": self._can_packets,
        "error": self._error,
      }


def run_wizard(out_prefix: Path) -> None:
  can_sock = messaging.sub_sock("can", conflate=False)
  ps_sock = messaging.sub_sock("pandaStates", conflate=False)
  can_path = out_prefix.with_suffix(".can.zst")
  events_path = out_prefix.with_suffix(".events.jsonl")
  compressor = zstd.ZstdCompressor()

  print(f"\nRecording CAN + pandaStates to {can_path} and bookmarks to {events_path}")
  print("Press Enter to start/end each step, 's' + Enter to skip, 'q' + Enter to finish.\n")

  with open(can_path, "wb") as raw_f, compressor.stream_writer(raw_f) as can_f, open(events_path, "w", encoding="utf-8") as ev_f:
    def pump_can() -> int:
      last_mono = 0
      for raw in messaging.drain_sock_raw(ps_sock):
        can_f.write(raw)
      for raw in messaging.drain_sock_raw(can_sock):
        can_f.write(raw)
        evt = messaging.log_from_bytes(raw)
        last_mono = evt.logMonoTime
      return last_mono

    def wait_enter(prompt: str) -> tuple[str, int]:
      print(prompt, end=" ", flush=True)
      last_mono = 0
      while True:
        m = pump_can()
        if m:
          last_mono = m
        r, _, _ = select.select([sys.stdin], [], [], 0.02)
        if r:
          return sys.stdin.readline().strip().lower(), last_mono

    for step_id, desc in TACOMA_WIZARD_STEPS:
      cmd, start_mono = wait_enter(f"\n[{step_id}] {desc}\n  Press Enter to START (s=skip, q=quit):")
      if cmd == "q":
        break
      if cmd == "s":
        continue
      ev_f.write(json.dumps({"step": step_id, "phase": "start", "logMonoTime": start_mono, "monoS": time.monotonic()}) + "\n")
      ev_f.flush()
      cmd, end_mono = wait_enter(f"  Recording [{step_id}]... Press Enter when DONE (q=quit):")
      ev_f.write(json.dumps({"step": step_id, "phase": "end", "logMonoTime": end_mono, "monoS": time.monotonic()}) + "\n")
      ev_f.flush()
      if cmd == "q":
        break


def main() -> None:
  parser = argparse.ArgumentParser(description="Collect Tacoma TSS 3.0 porting data (passive by default)")
  parser.add_argument("--out", default="/data/tacoma_port", help="Output path prefix")
  parser.add_argument("--census-seconds", type=float, default=10.0, help="Passive CAN census duration")
  parser.add_argument("--uds", action="store_true", help="Run active 11-bit + 29-bit UDS sweep")
  parser.add_argument("--direct-panda", action="store_true", help="Lease Panda directly from pandad for --uds (works without stopping card)")
  parser.add_argument("--allow-no-bus0-park", action="store_true", help="Bench-only: skip initial bus-0 0x0AA + Park check for --direct-panda")
  parser.add_argument("--force-uds", action="store_true", help="Run --uds even if card appears running")
  parser.add_argument("--wizard", action="store_true", help="Run scripted Tacoma bookmark capture")
  parser.add_argument("--non-interactive", action="store_true", help="Skip vehicle manifest prompt")
  args = parser.parse_args()

  out_prefix = Path(args.out)
  out_prefix.parent.mkdir(parents=True, exist_ok=True)
  report: dict = {"captured_mono_s": time.monotonic()}

  if not args.non_interactive:
    report["manifest"] = prompt_manifest()

  if args.uds:
    if args.direct_panda:
      print("Leasing Panda directly for 11-bit P5 + 29-bit P6 UDS sweep...")
      report["uds"] = run_direct_panda_uds_sweep(require_bus0_park=not args.allow_no_bus0_park)
    else:
      if card_is_running() and not args.force_uds:
        raise SystemExit("Refusing --uds while selfdrive.car.card is running (use --direct-panda or stop card).")
      print("Waiting for pandad ELM327 mode...")
      params = Params()
      ok, model, initial_mux = wait_for_elm327(params)
      if not ok:
        raise SystemExit(
          f"pandad is in safetyModel={model!r}, expected 'elm327'. " +
          "Use --direct-panda, or run manager with BLOCK=card and ignition on so hardwared publishes deviceState.started=True."
        )
      print("Running 11-bit P5 + 29-bit P6 UDS sweep...")
      can_sock = messaging.sub_sock("can", timeout=50)
      sendcan_sock = messaging.pub_sock("sendcan")
      can_recv, can_send = can_comm_callbacks(can_sock, sendcan_sock)
      mux = BoundedObdMux(params, initial_enabled=initial_mux)
      report["uds"] = query_uds_sweep(can_recv, can_send, mux.set)
    for key, info in report["uds"].get("eps_cpu_summary", {}).items():
      print(f"EPS architecture ({key}): {info['architecture']} (cpu_count={info['cpu_count']}, ids={info['calibration_ids']})")

  print(f"Capturing {args.census_seconds:.1f}s per-bus CAN/CAN-FD census...")
  report["census"] = capture_can_census(args.census_seconds)

  manifest_path = out_prefix.with_suffix(".manifest.json")
  manifest_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
  print(f"Saved Tacoma capture manifest to {manifest_path}")

  if args.wizard:
    run_wizard(out_prefix)


if __name__ == "__main__":
  main()
