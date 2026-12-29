import contextlib
import hashlib
import io
import json
import logging
import struct
import time
from pathlib import Path

import pytest

from opendbc.can import CANPacker
from opendbc.car.carlog import carlog
from opendbc.car.toyota.values import CAR, DBC
from opendbc.car.uds import ACCESS_TYPE, SESSION_TYPE
from openpilot.selfdrive.ui.tacoma_port_runner import TacomaPortRunner
from tools.scripts.car import tacoma_eps_codeflash as mod

APP_F181 = b"\x018965F0401000\x00\x00\x00\x00"
DUAL_F181 = b"\x028965F3401200\x00\x00\x00\x008965F3402200\x00\x00\x00\x00"


def _manifest(identity=APP_F181):
  return {"uds": {"ecus": {
    "eps_obd": {"ecu": "eps_p5", "bus": 1, "obd_mux": True, "dids": {"F181_app_sw": {"hex": identity.hex()}}},
    "eps_normal": {"ecu": "eps_p5", "bus": 1, "obd_mux": False, "dids": {"F181_app_sw": {"hex": identity.hex()}}},
    "eps_b0": {"ecu": "eps_p5", "bus": 0, "obd_mux": False, "dids": {"F181_app_sw": {"hex": identity.hex()}}},
  }}}


def test_payload_is_exact_referenced_artifact():
  payload = mod.load_payload()
  assert len(payload) == 4096
  assert hashlib.sha256(payload).hexdigest() == "860f8a3418d23ccfd0861a97efdb9e1d23a8854c3a629b8d7b6821eb93d0b588"


def test_latest_target_uses_measured_routes_and_single_cpu(tmp_path):
  (tmp_path / "tacoma_uds.manifest.json").write_text(json.dumps(_manifest()), encoding="utf-8")
  time.sleep(0.002)
  (tmp_path / "tacoma_census.manifest.json").write_text(json.dumps({"census": {}}), encoding="utf-8")

  target = mod.find_latest_eps_target(tmp_path)
  assert target["app_f181_hex"] == APP_F181.hex()
  assert target["routes"] == [(1, 1), (0, 1), (1, 0)]

  (tmp_path / "tacoma_dual.manifest.json").write_text(json.dumps(_manifest(DUAL_F181)), encoding="utf-8")
  with pytest.raises(mod.CodeflashDumpError, match="single-CPU"):
    mod.find_latest_eps_target(tmp_path)


def test_security_access_ledger_blocks_rejected_key(tmp_path):
  ledger = mod.SecurityAccessLedger(tmp_path / "security.json")
  ledger.check_allowed("serial", APP_F181)
  ledger.record("serial", APP_F181, "rejected", 0x35)
  with pytest.raises(mod.CodeflashDumpError, match="0x35"):
    ledger.check_allowed("serial", APP_F181)
  other_app = b"\x018965F9999000\x00\x00\x00\x00"
  ledger.check_allowed("other", other_app)
  ledger.record("serial", APP_F181, "accepted")
  ledger.check_allowed("serial", APP_F181)

  ledger.record("other", other_app, "rejected", 0x37)
  ledger.check_allowed("other", other_app)


def test_security_ledger_cross_serial_and_corruption_fail_closed(tmp_path):
  path = tmp_path / "security.json"
  ledger = mod.SecurityAccessLedger(path)
  ledger.record("", APP_F181, "rejected", 0x35)
  with pytest.raises(mod.CodeflashDumpError, match="0x35"):
    ledger.check_allowed("new-serial", APP_F181)
  ledger.record("new-serial", APP_F181, "accepted")
  ledger.check_allowed("new-serial", APP_F181)
  with pytest.raises(mod.CodeflashDumpError, match="0x35"):
    ledger.check_allowed("", APP_F181)

  path.write_text("{corrupt", encoding="utf-8")
  with pytest.raises(mod.CodeflashDumpError, match="Unreadable"):
    ledger.check_allowed("new-serial", APP_F181)


def test_security_acceptance_is_per_serial_and_pending_blocks(tmp_path, monkeypatch):
  ledger = mod.SecurityAccessLedger(tmp_path / "security.json")
  ledger.record("known-good", APP_F181, "accepted")
  ledger.record("rejected", APP_F181, "rejected", 0x35)
  ledger.check_allowed("known-good", APP_F181)
  with pytest.raises(mod.CodeflashDumpError, match="0x35"):
    ledger.check_allowed("rejected", APP_F181)

  ledger.record("known-good", APP_F181, "pending")
  with pytest.raises(mod.CodeflashDumpError, match="interrupted"):
    ledger.check_allowed("known-good", APP_F181)
  ledger.record("known-good", APP_F181, "accepted")
  ledger.check_allowed("known-good", APP_F181)

  # A later 0x35 rejection or post-TX error must override earlier acceptance
  ledger.record("known-good", APP_F181, "rejected", 0x35)
  with pytest.raises(mod.CodeflashDumpError, match="0x35"):
    ledger.check_allowed("known-good", APP_F181)

  err_ledger = mod.SecurityAccessLedger(tmp_path / "security_err.json")
  err_ledger.record("serial", APP_F181, "accepted")
  err_ledger.record("serial", APP_F181, "error")
  with pytest.raises(mod.CodeflashDumpError, match="indeterminate error"):
    err_ledger.check_allowed("serial", APP_F181)

  bad_path = tmp_path / "security_bad_record.json"
  bad_path.write_text(json.dumps({"attempts": {"serial": ["not-a-dict"]}}), encoding="utf-8")
  with pytest.raises(mod.CodeflashDumpError, match="Invalid EPS SecurityAccess history"):
    mod.SecurityAccessLedger(bad_path).check_allowed("serial", APP_F181)

  # A newer failure recorded under the fallback app-ID bucket (when serial read failed) must block the known serial
  stamps = iter(["2026-08-26T00:00:01.000+00:00", "2026-08-26T00:00:02.000+00:00"])
  monkeypatch.setattr(mod, "_utc_now", lambda: next(stamps))
  fb_ledger = mod.SecurityAccessLedger(tmp_path / "security_fallback.json")
  fb_ledger.record("known-serial", APP_F181, "accepted")
  fb_ledger.record("", APP_F181, "error")
  with pytest.raises(mod.CodeflashDumpError, match="indeterminate error"):
    fb_ledger.check_allowed("known-serial", APP_F181)


def test_read_serial_handles_uds_and_decode_errors():
  from opendbc.car.uds import MessageTimeoutError, NegativeResponseError

  class TimeoutClient:
    def read_data_by_identifier(self, _did):
      raise MessageTimeoutError("timeout")

  class NrcClient:
    def read_data_by_identifier(self, _did):
      raise NegativeResponseError("nrc", 0x22, 0x31)

  class BadUtfClient:
    def read_data_by_identifier(self, _did):
      return b"\xff\xfe"

  assert mod._read_serial(TimeoutClient()) == ""
  assert mod._read_serial(NrcClient()) == ""
  assert mod._read_serial(BadUtfClient()) == ""


def test_nrtd_guard_latches_ready_and_stale():
  guard = mod._CodeflashStandstillGuard(require_bus0_park=False)
  with pytest.raises(mod.VehicleNotParkedError, match="Not Ready"):
    guard.require_initial_confirmation()

  guard = mod._CodeflashStandstillGuard(require_bus0_park=False)
  guard.check_frames([(0x51E, bytes(8), 0)])
  guard.check_external()
  with pytest.raises(mod.VehicleNotParkedError, match="entered READY"):
    guard.check_frames([(0x51E, b"\x80" + bytes(7), 0)])

  fresh = mod._CodeflashStandstillGuard(require_bus0_park=False)
  fresh.check_frames([(0x51E, bytes(8), 0)])
  fresh._last_nrtd_mono = time.monotonic() - 4.0
  with pytest.raises(mod.VehicleNotParkedError, match="went stale"):
    fresh.check_external()


def test_uds_debug_redaction_restores_logging():
  output = io.StringIO()
  handler = logging.StreamHandler(output)
  previous = carlog.level
  carlog.addHandler(handler)
  carlog.setLevel(logging.DEBUG)
  try:
    with mod._redacted_uds_debug():
      carlog.debug("secret-seed-and-key")
    assert carlog.level == logging.DEBUG
    carlog.debug("visible-after-security")
  finally:
    carlog.removeHandler(handler)
    carlog.setLevel(previous)
  assert "secret-seed-and-key" not in output.getvalue()
  assert "visible-after-security" in output.getvalue()


def test_atomic_dump_pair(tmp_path, monkeypatch):
  dump_path, coverage_path = mod._write_dump_pair(tmp_path / "capture", b"image", b"\x01")
  assert (tmp_path / "capture.bin").read_bytes() == b"image"
  assert (tmp_path / "capture.coverage.bin").read_bytes() == b"\x01"
  assert dump_path.endswith("capture.bin") and coverage_path.endswith("capture.coverage.bin")
  assert not list(tmp_path.glob("*.tmp"))

  # If replacing dump fails after replacing coverage, no orphan coverage file remains
  real_replace = mod.os.replace
  calls = {"n": 0}

  def fail_second_replace(src, dst):
    calls["n"] += 1
    if calls["n"] == 2:
      raise OSError("disk full")
    return real_replace(src, dst)

  monkeypatch.setattr(mod.os, "replace", fail_second_replace)
  with pytest.raises(OSError, match="disk full"):
    mod._write_dump_pair(tmp_path / "orphan", b"image", b"\x01")
  assert not (tmp_path / "orphan.bin").exists()
  assert not (tmp_path / "orphan.coverage.bin").exists()
  assert not list(tmp_path.glob("*.tmp"))


def _stream_frame(address, word, bus=1):
  return mod.EPS_RX, struct.pack("<I", 0x07 | (address << 8)) + word, bus


def test_reassembler_coverage_duplicates_and_conflicts():
  stream = mod.CodeflashReassembler(0, 0x10, bus=1)
  for address in range(0, 0x10, 4):
    assert stream.feed(_stream_frame(address, bytes([address]) * 4))
  assert stream.complete
  assert bytes(stream.coverage) == b"\x01" * 4

  assert not stream.feed(_stream_frame(0, b"\x00" * 4))
  assert stream.duplicate_words == 1
  assert not stream.feed(_stream_frame(0, b"\xff" * 4))
  assert stream.conflicts == 1
  assert not stream.complete


class FakePanda:
  def __init__(self):
    packer = CANPacker(DBC[CAR.TOYOTA_TACOMA_TSS3]["pt"])
    ws_addr, ws_dat, _ = packer.make_can_msg("WHEEL_SPEEDS", 0, {
      "WHEEL_SPEED_FL": 0.0, "WHEEL_SPEED_FR": 0.0, "WHEEL_SPEED_RL": 0.0, "WHEEL_SPEED_RR": 0.0,
    })
    gear_addr, gear_dat, _ = packer.make_can_msg("GEAR_PACKET", 0, {"GEAR": 128})
    self.stock = [(ws_addr, ws_dat, 0), (gear_addr, gear_dat, 0), (0x51E, bytes(8), 0)]
    self.rx = []

  def set_canfd_auto(self, _bus, _enabled):
    pass

  def set_safety_mode(self, _mode, _param):
    pass

  def set_obd(self, _enabled):
    pass

  def can_clear(self, _bus):
    pass

  def can_recv(self):
    if self.rx:
      batch, self.rx = self.rx, []
      return batch
    return list(self.stock)

  def can_send(self, _addr, _dat, _bus, **_kwargs):
    pass

  def can_send_many(self, _msgs, **_kwargs):
    pass


class FakeUds:
  panda = None
  boot = False
  application = APP_F181

  def __init__(self, panda, _tx, _rx, _bus, **_kwargs):
    self.panda = panda

  def diagnostic_session_control(self, session):
    if session == SESSION_TYPE.PROGRAMMING:
      type(self).boot = True

  def read_data_by_identifier(self, did):
    if did == 0xF181:
      return mod.EXPECTED_BOOT_F181 if type(self).boot else type(self).application
    if did == 0xF18C:
      return b"TESTSERIAL0001"
    raise AssertionError(did)

  def security_access(self, access_type, data_record=None):
    assert data_record is None or len(data_record) == 16
    if access_type == ACCESS_TYPE.REQUEST_SEED:
      return b"\x11" * 16
    return None

  def write_data_by_identifier(self, _did, _data):
    pass

  def _uds_request(self, _service, data):
    assert data

  def transfer_data(self, _block, _data):
    pass

  def request_transfer_exit(self):
    pass

  def routine_control(self, _control, _routine, _data):
    pass


def test_application_mismatch_blocks_before_programming():
  panda = FakePanda()
  FakeUds.boot = False
  FakeUds.application = b"\x018965F9999000\x00\x00\x00\x00"
  original = mod.UdsClient
  mod.UdsClient = FakeUds
  try:
    with pytest.raises(mod.CodeflashDumpError, match="identity changed"):
      mod._connect_application(panda, {"app_f181_hex": APP_F181.hex(), "routes": [(1, 1)]})
    assert not FakeUds.boot
  finally:
    mod.UdsClient = original
    FakeUds.application = APP_F181


def test_full_mocked_acquisition_and_runner(tmp_path, monkeypatch):
  panda = FakePanda()
  FakeUds.boot = False
  FakeUds.application = APP_F181
  monkeypatch.setattr(mod, "UdsClient", FakeUds)
  monkeypatch.setattr(mod, "BUS0_STANDSTILL_SNIFF_S", 0.02)
  monkeypatch.setattr(mod, "MAX_SECONDS", 2.0)

  @contextlib.contextmanager
  def lease():
    yield panda

  monkeypatch.setattr(mod, "direct_panda_lease", lease)
  real_reassembler = mod.CodeflashReassembler
  monkeypatch.setattr(mod, "CodeflashReassembler", lambda bus=1: real_reassembler(0, 0x40, bus))

  def trigger(_panda, _payload, _addr, bus):
    for address in range(0, 0x40, 4):
      panda.rx.append(_stream_frame(address, struct.pack("<I", address ^ 0xA5A5A5A5), bus))

  monkeypatch.setattr(mod, "isotp_send", trigger)
  target = {"app_f181_hex": APP_F181.hex(), "routes": [(1, 1)]}
  progress = []
  result = mod.run_eps_codeflash_dump(target, tmp_path, progress_cb=progress.append)

  assert result["status"] == "complete"
  assert result["unique_words"] == result["expected_words"] == 16
  assert result["coverage_percent"] == 100.0
  assert Path(result["dump_path"]).stat().st_size == 0x40
  assert Path(result["coverage_path"]).read_bytes() == b"\x01" * 16
  report_text = Path(result["run_path"]).read_text(encoding="utf-8")
  assert json.loads(report_text)["target"]["selected_route"] == {"bus": 1, "param": 1}
  assert (b"\x11" * 16).hex() not in report_text
  assert "seed_hex" not in report_text and "key_hex" not in report_text
  assert any(p.get("stage") == "CodeFlash stream" for p in progress)

  runner = TacomaPortRunner(out_dir=tmp_path / "ui", realdata_dir=tmp_path / "realdata")
  # Unconfirmed stock recovery must not present green done=True / error=False
  started = runner.start_eps_codeflash_dump(
    can_scan_fn=lambda: (True, ""),
    target_fn=lambda _out: target,
    dump_fn=lambda *_args, **_kwargs: result,
  )
  assert started
  deadline = time.monotonic() + 2.0
  while runner.snapshot()["busy"] and time.monotonic() < deadline:
    time.sleep(0.005)
  snap = runner.snapshot()
  assert snap["error"] and not snap["done"]
  assert snap["title"] == "Cycle ignition to restore EPS"
  assert snap["detail"].splitlines()[0] == "Cycle ignition to restore EPS"
  assert "COMPLETE: 100.0%" in snap["detail"]
  assert snap["output_path"] == result["dump_path"]

  # Confirmed stock recovery marks done=True and error=False
  recovered_result = dict(result, stock_application_responding=True, stock_recovery_state="responding")
  started = runner.start_eps_codeflash_dump(
    can_scan_fn=lambda: (True, ""),
    target_fn=lambda _out: target,
    dump_fn=lambda *_args, **_kwargs: recovered_result,
  )
  assert started
  deadline = time.monotonic() + 2.0
  while runner.snapshot()["busy"] and time.monotonic() < deadline:
    time.sleep(0.005)
  snap = runner.snapshot()
  assert snap["done"] and not snap["error"]
  assert "COMPLETE: 100.0%" in snap["detail"]
  assert snap["output_path"] == result["dump_path"]


def test_runner_blocked_call_does_not_clear_active_worker_and_reports_conflicts(tmp_path):
  import threading

  release = threading.Event()
  entered = threading.Event()
  runner = TacomaPortRunner(out_dir=tmp_path / "ui", realdata_dir=tmp_path / "realdata")

  def slow_dump(*_args, **_kwargs):
    entered.set()
    release.wait(timeout=2.0)
    return {
      "status": "failed",
      "coverage_percent": 100.0,
      "unique_words": 16,
      "expected_words": 16,
      "conflicts": 2,
      "stock_application_responding": True,
      "dump_path": str(tmp_path / "partial.bin"),
      "run_path": str(tmp_path / "run.json"),
    }

  assert runner.start_eps_codeflash_dump(
    can_scan_fn=lambda: (True, ""),
    target_fn=lambda _out: {"app_f181_hex": APP_F181.hex(), "routes": [(1, 1)]},
    dump_fn=slow_dump,
  )
  assert entered.wait(timeout=1.0)
  # A blocked call while busy must NOT reset busy=False or clobber active status
  assert not runner.start_eps_codeflash_dump(can_scan_fn=lambda: (False, "shift into Park"))
  assert not runner.start_uds_scan(can_scan_fn=lambda: (False, "shift into Park"))
  mid = runner.snapshot()
  assert mid["busy"] is True
  assert mid["action"] == "codeflash"

  release.set()
  deadline = time.monotonic() + 2.0
  while runner.snapshot()["busy"] and time.monotonic() < deadline:
    time.sleep(0.005)
  snap = runner.snapshot()
  assert snap["error"] and not snap["done"]
  assert snap["title"] == "EPS CodeFlash conflict"
  assert "2 conflicts" in snap["detail"]

  # Partial or conflict capture with unconfirmed recovery still prioritizes Cycle ignition title
  partial_unrecovered = {
    "status": "partial",
    "coverage_percent": 50.0,
    "unique_words": 8,
    "expected_words": 16,
    "conflicts": 0,
    "stock_application_responding": False,
    "dump_path": str(tmp_path / "partial_unrec.bin"),
    "run_path": str(tmp_path / "run_unrec.json"),
  }
  assert runner.start_eps_codeflash_dump(
    can_scan_fn=lambda: (True, ""),
    target_fn=lambda _out: {"app_f181_hex": APP_F181.hex(), "routes": [(1, 1)]},
    dump_fn=lambda *_args, **_kwargs: partial_unrecovered,
  )
  deadline = time.monotonic() + 2.0
  while runner.snapshot()["busy"] and time.monotonic() < deadline:
    time.sleep(0.005)
  snap_unrec = runner.snapshot()
  assert snap_unrec["error"] and snap_unrec["title"] == "Cycle ignition to restore EPS"
  assert "PARTIAL: 50.0%" in snap_unrec["detail"]

  # Subsequent blocked call when idle clears stale output_path
  assert not runner.start_eps_codeflash_dump(can_scan_fn=lambda: (False, "shift into Park"))
  blocked = runner.snapshot()
  assert blocked["error"] and blocked["output_path"] == ""


def test_probe_stock_application_classifies_abort_during_probe(monkeypatch):
  guard = mod._CodeflashStandstillGuard(require_bus0_park=False)
  guard.check_frames([(0x51E, bytes(8), 0)])
  panda = mod._GuardedPanda(FakePanda(), guard)

  class AbortingUds:
    def __init__(self, *_args, **_kwargs):
      pass

    def read_data_by_identifier(self, _did):
      guard.check_frames([(0x51E, b"\x80" + bytes(7), 0)])

  monkeypatch.setattr(mod, "UdsClient", AbortingUds)
  responding, state = mod._probe_stock_application(panda, 1, 1, APP_F181)
  assert responding is None
  assert state == "aborted_during_probe"


def test_abort_skips_recovery_probe_and_safety_mode_change(tmp_path, monkeypatch):
  safety_calls = []

  class TrackingPanda(FakePanda):
    def set_safety_mode(self, mode, param):
      safety_calls.append((mode, param))

  panda = TrackingPanda()
  FakeUds.boot = False
  FakeUds.application = APP_F181
  monkeypatch.setattr(mod, "UdsClient", FakeUds)
  monkeypatch.setattr(mod, "BUS0_STANDSTILL_SNIFF_S", 0.02)

  @contextlib.contextmanager
  def lease():
    yield panda

  def abort_in_boot(client):
    FakeUds.boot = True
    # Trigger READY abort on the active guard after programming_attempted=True
    client.panda._guard.check_frames([(0x51E, b"\x80" + bytes(7), 0)])

  monkeypatch.setattr(mod, "direct_panda_lease", lease)
  monkeypatch.setattr(mod, "_enter_bootloader", abort_in_boot)
  target = {"app_f181_hex": APP_F181.hex(), "routes": [(1, 1)]}
  with pytest.raises(mod.CodeflashDumpError, match="recovery probe skipped after safety abort"):
    mod.run_eps_codeflash_dump(target, tmp_path)

  # Only the initial _connect_application set_safety_mode ran; finally did NOT re-enter elm327
  assert len(safety_calls) == 1
  run_path = next(tmp_path.glob("*.run.json"))
  result = json.loads(run_path.read_text(encoding="utf-8"))["result"]
  assert result["stock_recovery_state"] == "skipped_after_abort"


def test_lease_cleanup_failure_preserves_saved_dump_paths(tmp_path, monkeypatch):
  panda = FakePanda()
  FakeUds.boot = False
  FakeUds.application = APP_F181
  monkeypatch.setattr(mod, "UdsClient", FakeUds)
  monkeypatch.setattr(mod, "BUS0_STANDSTILL_SNIFF_S", 0.02)
  monkeypatch.setattr(mod, "MAX_SECONDS", 2.0)

  @contextlib.contextmanager
  def failing_exit_lease():
    yield panda
    raise RuntimeError("Panda restore failed")

  monkeypatch.setattr(mod, "direct_panda_lease", failing_exit_lease)
  real_reassembler = mod.CodeflashReassembler
  monkeypatch.setattr(mod, "CodeflashReassembler", lambda bus=1: real_reassembler(0, 0x10, bus))

  def trigger(_panda, _payload, _addr, bus):
    for address in range(0, 0x10, 4):
      panda.rx.append(_stream_frame(address, struct.pack("<I", address), bus))

  monkeypatch.setattr(mod, "isotp_send", trigger)
  target = {"app_f181_hex": APP_F181.hex(), "routes": [(1, 1)]}
  with pytest.raises(mod.CodeflashDumpError, match="Panda restore failed") as exc_info:
    mod.run_eps_codeflash_dump(target, tmp_path)

  run_path = next(tmp_path.glob("*.run.json"))
  result = json.loads(run_path.read_text(encoding="utf-8"))["result"]
  assert result["status"] == "failed"
  assert result["dump_path"].endswith(".bin")
  assert result["coverage_path"].endswith(".coverage.bin")
  assert result["unique_words"] == 4
  assert exc_info.value.result["dump_path"] == result["dump_path"]

  # Runner preserves saved dump_path even when lease cleanup raises CodeflashDumpError
  runner = TacomaPortRunner(out_dir=tmp_path / "ui2", realdata_dir=tmp_path / "realdata2")

  def raise_with_saved(*_args, **_kwargs):
    raise exc_info.value

  assert runner.start_eps_codeflash_dump(
    can_scan_fn=lambda: (True, ""),
    target_fn=lambda _out: target,
    dump_fn=raise_with_saved,
  )
  deadline = time.monotonic() + 2.0
  while runner.snapshot()["busy"] and time.monotonic() < deadline:
    time.sleep(0.005)
  snap = runner.snapshot()
  assert snap["error"] and snap["output_path"] == result["dump_path"]


def test_programming_failure_reports_stock_recovery(tmp_path, monkeypatch):
  panda = FakePanda()
  FakeUds.boot = False
  FakeUds.application = APP_F181
  monkeypatch.setattr(mod, "UdsClient", FakeUds)
  monkeypatch.setattr(mod, "BUS0_STANDSTILL_SNIFF_S", 0.02)

  @contextlib.contextmanager
  def lease():
    yield panda

  def fail_handoff(_client):
    FakeUds.boot = True
    raise mod.CodeflashDumpError("unexpected boot identity")

  monkeypatch.setattr(mod, "direct_panda_lease", lease)
  monkeypatch.setattr(mod, "_enter_bootloader", fail_handoff)
  target = {"app_f181_hex": APP_F181.hex(), "routes": [(1, 1)]}
  with pytest.raises(mod.CodeflashDumpError, match="cycle ignition"):
    mod.run_eps_codeflash_dump(target, tmp_path)

  run_path = next(tmp_path.glob("*.run.json"))
  result = json.loads(run_path.read_text(encoding="utf-8"))["result"]
  assert result["status"] == "failed"
  assert result["stock_application_responding"] is False
  assert result["stock_recovery_state"] == "bootloader_or_mismatch"
  assert "still in bootloader or unexpected identity" in result["error"]


def test_mici_codeflash_confirmation_and_start(monkeypatch):
  from types import SimpleNamespace
  from openpilot.selfdrive.ui.mici.layouts.settings import tacoma_port as ui

  pushed = []
  confirmation = object()
  monkeypatch.setattr(ui, "TacomaCodeflashConfirmPage", lambda on_confirm: confirmation)
  monkeypatch.setattr(ui.gui_app, "push_widget", pushed.append)
  ui.TacomaPortPage._on_codeflash(SimpleNamespace(_start_codeflash=lambda: None))
  assert pushed == [confirmation]

  calls = {}

  class Runner:
    @staticmethod
    def start_eps_codeflash_dump(**kwargs):
      calls.update(kwargs)
      return True

  from openpilot.system.ui.widgets.scroller import _Scroller

  scroller = _Scroller([], horizontal=True)
  scroller.scroll_panel.set_offset(-420.0)
  page = SimpleNamespace(
    _runner=Runner(),
    _can_scan_uds=lambda: (True, ""),
    _scroller=scroller,
    _scroll_to_status=lambda: ui.TacomaPortPage._scroll_to_status(page),
  )
  ui.TacomaPortPage._start_codeflash(page)
  assert calls["can_scan_fn"]() == (True, "")
  assert calls["engaged_fn"]() == bool(ui.ui_state.engaged)
  assert scroller._scrolling_to[0] == 0.0


def test_tici_codeflash_confirmation_and_start(monkeypatch):
  from types import SimpleNamespace
  from openpilot.selfdrive.ui.layouts.settings import tacoma_port as ui
  from openpilot.system.ui.widgets import DialogResult

  dialog_args = {}
  dialog_pos = []
  dialog = object()

  def make_dialog(*args, **kwargs):
    dialog_pos.extend(args)
    dialog_args.update(kwargs)
    return dialog

  pushed = []
  monkeypatch.setattr(ui, "ConfirmDialog", make_dialog)
  monkeypatch.setattr(ui.gui_app, "push_widget", pushed.append)
  ui.TacomaPortDialog._on_codeflash(SimpleNamespace(_on_codeflash_confirmed=lambda _result: None))
  assert pushed == [dialog]
  assert dialog_args["rich"] is True
  assert "<p>" in dialog_pos[0] and "\n\n" not in dialog_pos[0]

  calls = []

  class Runner:
    @staticmethod
    def start_eps_codeflash_dump(**kwargs):
      calls.append(kwargs)
      return True

  page = SimpleNamespace(_runner=Runner(), _can_scan_uds=lambda: (True, ""))
  ui.TacomaPortDialog._on_codeflash_confirmed(page, DialogResult.CANCEL)
  assert not calls
  ui.TacomaPortDialog._on_codeflash_confirmed(page, DialogResult.CONFIRM)
  assert len(calls) == 1
  assert calls[0]["engaged_fn"]() == bool(ui.ui_state.engaged)
