"""Identity-guarded Toyota Tacoma EPS CodeFlash acquisition for bench research."""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import struct
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from Crypto.Cipher import AES
from opendbc.car.carlog import carlog
from opendbc.car.isotp import isotp_send
from opendbc.car.structs import CarParams
from opendbc.car.uds import (
  ACCESS_TYPE,
  ROUTINE_CONTROL_TYPE,
  SERVICE_TYPE,
  SESSION_TYPE,
  InvalidServiceIdError,
  InvalidSubAddressError,
  InvalidSubFunctionError,
  MessageTimeoutError,
  NegativeResponseError,
  UdsClient,
)
from openpilot.common.utils import atomic_write
from panda.python.spi import PandaSpiException
from tools.scripts.car.analyze_tacoma_route import classify_eps_f181
from tools.scripts.car.collect_tacoma_port_data import (
  BUS0_GEAR_STALE_S,
  BUS0_STANDSTILL_SNIFF_S,
  VehicleNotParkedError,
  _Bus0StandstillGuard,
  direct_panda_lease,
)

EPS_TX = 0x7A1
EPS_RX = 0x7A9
CODEFLASH_START = 0x00000000
CODEFLASH_END = 0x00200000
EXPECTED_BOOT_F181 = b"\x02" + b"!" * 32
PAYLOAD_PATH = Path(__file__).with_name("tacoma_eps_codeflash_payload.bin")
PAYLOAD_SHA256 = "860f8a3418d23ccfd0861a97efdb9e1d23a8854c3a629b8d7b6821eb93d0b588"
PAYLOAD_LOAD_ADDR = 0xFEBF0000
PAYLOAD_LOAD_SIZE = 0x1000
TRIGGER_ADDR = 0x000E0000
TRIGGER_SIZE = 0x00008000
BOOT_SA_SECRET = bytes.fromhex("f05f36b7d78c03e24ab4faef2a57d044")
IDLE_TIMEOUT_S = 10.0
MAX_SECONDS = 1200.0
RESPONSE_PENDING = bytes.fromhex("037f317800000000")
SECURITY_LOG_NAME = "eps_security_access.json"
UDS_ERRORS = (InvalidServiceIdError, InvalidSubAddressError, InvalidSubFunctionError, MessageTimeoutError, NegativeResponseError)


class CodeflashDumpError(RuntimeError):
  def __init__(self, message: str, *, result: dict[str, Any] | None = None):
    super().__init__(message)
    self.result = result


def _utc_now() -> str:
  return datetime.now(UTC).isoformat(timespec="milliseconds")


def load_payload(path: Path = PAYLOAD_PATH) -> bytes:
  payload = path.read_bytes()
  if len(payload) != PAYLOAD_LOAD_SIZE or hashlib.sha256(payload).hexdigest() != PAYLOAD_SHA256:
    raise CodeflashDumpError("CodeFlash payload hash/size mismatch")
  return payload


def _target_from_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
  uds = manifest.get("uds")
  ecus = uds.get("ecus") if isinstance(uds, dict) else None
  if not isinstance(ecus, dict):
    raise CodeflashDumpError("Latest ECU scan has no ECU records. Run Scan ECUs + EPS again.")

  identities: set[bytes] = set()
  routes: set[tuple[int, int]] = set()
  for record in ecus.values():
    if not isinstance(record, dict) or record.get("ecu") != "eps_p5":
      continue
    dids = record.get("dids")
    did = dids.get("F181_app_sw") if isinstance(dids, dict) else None
    try:
      identity = bytes.fromhex(did["hex"]) if isinstance(did, dict) else b""
    except (KeyError, TypeError, ValueError):
      identity = b""
    if not identity:
      continue
    arch = classify_eps_f181(identity)
    if arch["architecture"] != "single_cpu":
      raise CodeflashDumpError("CodeFlash dump requires the single-CPU EPS profile; scanned identity is not SINGLE_CPU.")
    identities.add(identity)
    routes.add((int(record["bus"]), 0 if record.get("obd_mux") else 1))

  if not identities or not routes:
    raise CodeflashDumpError("No EPS F181 identity in latest scan. Run Scan ECUs + EPS first.")
  if len(identities) != 1:
    raise CodeflashDumpError("Latest scan contains conflicting EPS identities. Scan this vehicle again.")
  route_order = {(1, 1): 0, (0, 1): 1, (1, 0): 2}
  return {
    "app_f181_hex": next(iter(identities)).hex(),
    "routes": sorted(routes, key=lambda route: (route_order.get(route, 99), route)),
  }


def find_latest_eps_target(out_dir: Path) -> dict[str, Any]:
  manifests = [p for p in out_dir.glob("*.manifest.json") if p.is_file()]
  manifests.sort(key=lambda p: p.stat().st_mtime, reverse=True)
  for path in manifests:
    try:
      manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
      raise CodeflashDumpError(f"Unreadable Tacoma manifest: {path.name}") from exc
    if isinstance(manifest, dict) and isinstance(manifest.get("uds"), dict):
      target = _target_from_manifest(manifest)
      target["manifest_path"] = str(path)
      return target
  raise CodeflashDumpError("Run Scan ECUs + EPS before CodeFlash dump.")


class SecurityAccessLedger:
  def __init__(self, path: Path):
    self._path = path

  @staticmethod
  def _key(ecu_serial: str, app_f181: bytes) -> str:
    return ecu_serial or app_f181.hex()

  def _read(self) -> dict[str, Any]:
    try:
      data = json.loads(self._path.read_text(encoding="utf-8"))
    except FileNotFoundError:
      return {"attempts": {}}
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
      raise CodeflashDumpError("Unreadable EPS SecurityAccess history; refusing another key attempt.") from exc
    if not isinstance(data, dict) or not isinstance(data.get("attempts"), dict):
      raise CodeflashDumpError("Invalid EPS SecurityAccess history; refusing another key attempt.")
    return data

  @staticmethod
  def _validate_records(records: Any) -> list[dict[str, Any]]:
    if not isinstance(records, list) or not all(isinstance(item, dict) for item in records):
      raise CodeflashDumpError("Invalid EPS SecurityAccess history; refusing another key attempt.")
    return records

  @staticmethod
  def _is_not_older(candidate: dict[str, Any], reference: dict[str, Any]) -> bool:
    cand_seq = candidate.get("seq")
    ref_seq = reference.get("seq")
    if isinstance(cand_seq, int) and not isinstance(cand_seq, bool) and isinstance(ref_seq, int) and not isinstance(ref_seq, bool):
      return cand_seq >= ref_seq
    cand_at = candidate.get("at")
    ref_at = reference.get("at")
    if isinstance(cand_at, str) and isinstance(ref_at, str):
      return cand_at >= ref_at
    return True

  @staticmethod
  def _is_blocking_record(record: dict[str, Any]) -> bool:
    outcome = record.get("outcome")
    return (outcome == "rejected" and record.get("error_code") in (0x35, 0x36)) or outcome == "error"

  @staticmethod
  def _matching_attempts(data: dict[str, Any], ecu_serial: str, app_f181: bytes) -> list[dict[str, Any]]:
    bucket = SecurityAccessLedger._key(ecu_serial, app_f181)
    attempts = []
    for key, raw_records in data["attempts"].items():
      records = SecurityAccessLedger._validate_records(raw_records)
      attempts.extend(a for a in records if key == bucket or a.get("app_f181_hex") == app_f181.hex())
    return attempts

  def check_allowed(self, ecu_serial: str, app_f181: bytes) -> None:
    data = self._read()
    bucket = self._key(ecu_serial, app_f181)
    attempts = self._matching_attempts(data, ecu_serial, app_f181)
    bucket_attempts = self._validate_records(data["attempts"].get(bucket, []))
    for raw_records in data["attempts"].values():
      records = self._validate_records(raw_records)
      if records and records[-1].get("outcome") == "pending":
        raise CodeflashDumpError("Previous EPS boot SecurityAccess attempt was interrupted; refusing another key attempt.")

    last_accepted_idx = -1
    for idx, record in enumerate(bucket_attempts):
      if record.get("outcome") == "accepted":
        last_accepted_idx = idx

    trailing_blocking = [a for a in bucket_attempts[last_accepted_idx + 1:] if self._is_blocking_record(a)]
    if trailing_blocking:
      if any(a.get("outcome") == "error" for a in trailing_blocking):
        raise CodeflashDumpError("Previous EPS boot SecurityAccess attempt had an indeterminate error; refusing another key attempt.")
      codes = ", ".join(sorted({f"0x{a['error_code']:02x}" for a in trailing_blocking if a.get("error_code") is not None}))
      raise CodeflashDumpError(f"This EPS rejected a boot security key ({codes}); refusing another key attempt.")

    if last_accepted_idx >= 0:
      # Also block if a newer failure was recorded under the fallback app-ID bucket (e.g. when serial read failed)
      fallback = app_f181.hex()
      if bucket != fallback and fallback in data["attempts"]:
        last_accepted = bucket_attempts[last_accepted_idx]
        fallback_records = self._validate_records(data["attempts"][fallback])
        newer_fallback_blocking = [
          a for a in fallback_records
          if self._is_blocking_record(a) and self._is_not_older(a, last_accepted)
        ]
        if newer_fallback_blocking:
          if any(a.get("outcome") == "error" for a in newer_fallback_blocking):
            raise CodeflashDumpError("Previous EPS boot SecurityAccess attempt had an indeterminate error; refusing another key attempt.")
          codes = ", ".join(sorted({f"0x{a['error_code']:02x}" for a in newer_fallback_blocking if a.get("error_code") is not None}))
          raise CodeflashDumpError(f"This EPS rejected a boot security key ({codes}); refusing another key attempt.")
      return

    blocking = [a for a in attempts if self._is_blocking_record(a)]
    if blocking:
      if any(a.get("outcome") == "error" for a in blocking):
        raise CodeflashDumpError("Previous EPS boot SecurityAccess attempt had an indeterminate error; refusing another key attempt.")
      codes = ", ".join(sorted({f"0x{a['error_code']:02x}" for a in blocking if a.get("error_code") is not None}))
      raise CodeflashDumpError(f"This EPS rejected a boot security key ({codes}); refusing another key attempt.")

  def record(self, ecu_serial: str, app_f181: bytes, outcome: str, error_code: int | None = None) -> None:
    data = self._read()
    bucket = self._key(ecu_serial, app_f181)
    attempts = self._validate_records(data["attempts"].setdefault(bucket, []))
    max_seq = 0
    for raw_records in data["attempts"].values():
      for item in self._validate_records(raw_records):
        item_seq = item.get("seq")
        if isinstance(item_seq, int) and not isinstance(item_seq, bool) and item_seq > max_seq:
          max_seq = item_seq
    raw_seq = data.get("seq", 0)
    base_seq = raw_seq if isinstance(raw_seq, int) and not isinstance(raw_seq, bool) else 0
    seq = max(base_seq, max_seq) + 1
    data["seq"] = seq
    attempts.append({"at": _utc_now(), "seq": seq, "outcome": outcome, "error_code": error_code, "app_f181_hex": app_f181.hex()})
    with atomic_write(str(self._path), "w", overwrite=True) as f:
      json.dump(data, f, indent=2, sort_keys=True)
      f.flush()
      os.fsync(f.fileno())


class _GuardedPanda:
  def __init__(self, panda: Any, guard: _Bus0StandstillGuard):
    self._panda = panda
    self._guard = guard

  def __getattr__(self, name: str) -> Any:
    return getattr(self._panda, name)

  def can_recv(self):
    frames = self._panda.can_recv()
    self._guard.check_frames(frames)
    return frames

  def can_send(self, addr: int, dat: bytes, bus: int, **kwargs) -> None:
    self._guard.check_external()
    self._panda.can_send(addr, dat, bus, **kwargs)

  def can_send_many(self, msgs, *, fd=False, timeout=500) -> None:
    frames = list(msgs)
    for i in range(0, len(frames), 8):
      self._guard.check_external()
      self._panda.can_send_many(frames[i:i + 8], fd=fd, timeout=timeout)
      if i + 8 < len(frames):
        time.sleep(0.002)


class CodeflashReassembler:
  def __init__(self, start: int = CODEFLASH_START, end: int = CODEFLASH_END, bus: int = 1):
    if start < 0 or end <= start or (end - start) % 4 or (start ^ (end - 1)) & 0xFF000000:
      raise ValueError("CodeFlash range must be 4-byte aligned and stay in one 16 MiB window")
    self.start = start
    self.end = end
    self.bus = bus
    self.image = bytearray(end - start)
    self.coverage = bytearray((end - start) // 4)
    self.unique_words = 0
    self.duplicate_words = 0
    self.conflicts = 0
    self.raw_rx_frames = 0

  @property
  def expected_words(self) -> int:
    return len(self.coverage)

  @property
  def complete(self) -> bool:
    return self.unique_words == self.expected_words and self.conflicts == 0

  def feed(self, frame) -> bool:
    addr = int(frame[0])
    data = bytes(frame[-2])
    bus = int(frame[-1])
    if bus != self.bus or addr != EPS_RX or len(data) < 8:
      return False
    self.raw_rx_frames += 1
    if data == RESPONSE_PENDING:
      return False
    word0 = struct.unpack("<I", data[:4])[0]
    if (word0 & 0xFF) != 0x07:
      return False
    address = (self.start & 0xFF000000) | ((word0 >> 8) & 0xFFFFFF)
    if address < self.start or address + 4 > self.end or address & 3:
      return False
    idx = (address - self.start) // 4
    word = data[4:8]
    off = idx * 4
    if self.coverage[idx]:
      self.duplicate_words += 1
      if self.image[off:off + 4] != word:
        self.conflicts += 1
      return False
    self.image[off:off + 4] = word
    self.coverage[idx] = 1
    self.unique_words += 1
    return True


class _CodeflashStandstillGuard(_Bus0StandstillGuard):
  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self._nrtd_seen = False
    self._last_nrtd_mono: float | None = None
    self._nrtd_seq = 0

  def check_external(self) -> None:
    super().check_external()
    if self._last_nrtd_mono is not None and time.monotonic() - self._last_nrtd_mono > BUS0_GEAR_STALE_S:
      self._abort("Bus-0 Not Ready status went stale - CodeFlash dump aborted")

  def require_initial_confirmation(self) -> None:
    super().require_initial_confirmation()
    if not self._nrtd_seen:
      self._abort("Could not confirm Not Ready to Drive from bus-0 0x51E")

  def check_frames(self, raw_frames: list[tuple[int, bytes, int]]) -> None:
    super().check_frames(raw_frames)
    ready = [bytes(dat) for addr, dat, src in raw_frames if src == 0 and addr == 0x51E and len(dat) == 8]
    if not ready:
      return
    if any((dat[0] >> 7) & 1 for dat in ready):
      self._abort("Vehicle entered READY - CodeFlash dump aborted")
    self._nrtd_seen = True
    self._last_nrtd_mono = time.monotonic()
    self._nrtd_seq += 1


def _require_fresh_nrtd(panda: _GuardedPanda, guard: _CodeflashStandstillGuard) -> None:
  sequence = guard._nrtd_seq
  deadline = time.monotonic() + 3.0
  while guard._nrtd_seq == sequence and time.monotonic() < deadline:
    panda.can_recv()
    time.sleep(0.005)
  if guard._nrtd_seq == sequence:
    raise CodeflashDumpError("No fresh Not Ready sample before CodeFlash trigger.")
  guard.check_external()


def _initial_guard_sniff(panda: _GuardedPanda, guard: _CodeflashStandstillGuard) -> None:
  panda.can_clear(0xFFFF)
  deadline = time.monotonic() + BUS0_STANDSTILL_SNIFF_S
  while time.monotonic() < deadline:
    panda.can_recv()
    time.sleep(0.005)
  guard.require_initial_confirmation()


def _read_serial(client: UdsClient) -> str:
  try:
    return bytes(client.read_data_by_identifier(0xF18C)).decode("ascii").strip("\x00 ")
  except (*UDS_ERRORS, UnicodeDecodeError):
    return ""


def _connect_application(panda: _GuardedPanda, target: dict[str, Any]) -> tuple[UdsClient, dict[str, int], str]:
  expected = bytes.fromhex(target["app_f181_hex"])
  observed: list[str] = []
  for bus, param in target["routes"]:
    panda.set_safety_mode(CarParams.SafetyModel.elm327, param)
    panda.set_obd(param == 0)
    time.sleep(0.05)
    client = UdsClient(panda, EPS_TX, EPS_RX, bus, timeout=0.5, response_pending_timeout=3.0)
    try:
      try:
        client.diagnostic_session_control(SESSION_TYPE.DEFAULT)
      except UDS_ERRORS:
        pass
      app_f181 = bytes(client.read_data_by_identifier(0xF181))
    except UDS_ERRORS:
      continue
    observed.append(app_f181.hex())
    if app_f181 != expected:
      raise CodeflashDumpError(f"EPS application identity changed since scan (observed {app_f181.hex()}). Dump blocked before PROGRAMMING.")
    return client, {"bus": bus, "param": param}, _read_serial(client)
  detail = f"; observed {observed}" if observed else ""
  raise CodeflashDumpError(f"EPS did not answer on a scanned route{detail}.")


def _enter_bootloader(client: UdsClient) -> UdsClient:
  client.diagnostic_session_control(SESSION_TYPE.DEFAULT)
  client.diagnostic_session_control(SESSION_TYPE.EXTENDED_DIAGNOSTIC)
  time.sleep(0.7)
  try:
    client.diagnostic_session_control(SESSION_TYPE.PROGRAMMING)
  except MessageTimeoutError:
    pass

  deadline = time.monotonic() + 8.0
  app_f181 = b""
  while time.monotonic() < deadline:
    try:
      boot_f181 = bytes(client.read_data_by_identifier(0xF181))
      if boot_f181 == EXPECTED_BOOT_F181:
        return client
      if boot_f181 != app_f181:
        app_f181 = boot_f181
    except UDS_ERRORS:
      pass
    time.sleep(0.1)
  if app_f181:
    raise CodeflashDumpError(f"Unexpected EPS boot identity {app_f181.hex()}; expected retained single-CPU boot profile.")
  raise CodeflashDumpError("EPS did not reappear on the preserved route after PROGRAMMING.")


@contextlib.contextmanager
def _redacted_uds_debug():
  previous = carlog.level
  carlog.setLevel(logging.CRITICAL)
  try:
    yield
  finally:
    carlog.setLevel(previous)


def _unlock_bootloader(client: UdsClient, ledger: SecurityAccessLedger, serial: str, app_f181: bytes) -> None:
  with _redacted_uds_debug():
    ledger.check_allowed(serial, app_f181)
    seed = bytes(client.security_access(ACCESS_TYPE.REQUEST_SEED, data_record=bytes(16)))
    if len(seed) != 16:
      raise CodeflashDumpError(f"Unexpected boot SecurityAccess seed length {len(seed)}")
    ledger.check_allowed(serial, app_f181)
    derived = AES.new(BOOT_SA_SECRET, AES.MODE_ECB).decrypt(bytes(16))
    key = AES.new(derived, AES.MODE_ECB).encrypt(seed)
    ledger.record(serial, app_f181, "pending")
    try:
      client.security_access(ACCESS_TYPE.SEND_KEY, key)
    except NegativeResponseError as exc:
      ledger.record(serial, app_f181, "rejected", int(exc.error_code))
      raise
    except UDS_ERRORS:
      ledger.record(serial, app_f181, "error")
      raise
    ledger.record(serial, app_f181, "accepted")


def _upload_payload(client: UdsClient, payload: bytes) -> tuple[str, bytes]:
  try:
    client.write_data_by_identifier(0x203, bytes(5))
    routine_magic = b"\x45\x00"
    variant = "old"
  except NegativeResponseError:
    client.write_data_by_identifier(0x203, b"\x01" + bytes(4))
    routine_magic = b"\x45\x01"
    variant = "new"
  client.write_data_by_identifier(0x201, bytes(16))
  client.write_data_by_identifier(0x202, bytes(16))
  request = b"\x01\x46\x01\x00" + struct.pack("!I", PAYLOAD_LOAD_ADDR) + struct.pack("!I", PAYLOAD_LOAD_SIZE)
  client._uds_request(SERVICE_TYPE.REQUEST_DOWNLOAD, data=request)
  for i in range(4):
    client.transfer_data(i + 1, payload[i * 0x400:(i + 1) * 0x400])
  client.request_transfer_exit()
  verify = routine_magic + struct.pack("!I", PAYLOAD_LOAD_ADDR) + struct.pack("!I", PAYLOAD_LOAD_SIZE)
  client.routine_control(ROUTINE_CONTROL_TYPE.START, 0x10F0, verify)
  trigger = b"\x31\x01\xff\x00" + routine_magic + struct.pack("!I", TRIGGER_ADDR) + struct.pack("!I", TRIGGER_SIZE)
  return variant, trigger


def _collect_stream(panda: _GuardedPanda, bus: int, progress_cb: Callable[[dict[str, Any]], None]) -> tuple[CodeflashReassembler, int, float]:
  stream = CodeflashReassembler(bus=bus)
  spi_errors = 0
  consecutive_spi_errors = 0
  started = time.monotonic()
  last_progress = started
  last_report = started
  while True:
    now = time.monotonic()
    if now - started > MAX_SECONDS or stream.complete or stream.conflicts:
      break
    try:
      batch = panda.can_recv()
      consecutive_spi_errors = 0
    except PandaSpiException:
      spi_errors += 1
      consecutive_spi_errors += 1
      if consecutive_spi_errors >= 100:
        break
      continue
    for frame in batch:
      if stream.feed(frame):
        last_progress = time.monotonic()
    now = time.monotonic()
    if not stream.complete and now - last_progress > IDLE_TIMEOUT_S:
      break
    if now - last_report >= 1.0:
      progress_cb({"stage": "CodeFlash stream", "status": "running", "unique_words": stream.unique_words,
                   "expected_words": stream.expected_words, "coverage_percent": stream.unique_words * 100.0 / stream.expected_words})
      last_report = now
    if not batch:
      time.sleep(0.001)
  return stream, spi_errors, time.monotonic() - started


def _write_dump_pair(base: Path, image: bytes, coverage: bytes) -> tuple[str, str]:
  dump_path = base.with_suffix(".bin")
  coverage_path = base.with_suffix(".coverage.bin")
  nonce = f"{os.getpid()}-{time.monotonic_ns()}"
  dump_tmp = dump_path.with_name(f".{dump_path.name}.{nonce}.tmp")
  coverage_tmp = coverage_path.with_name(f".{coverage_path.name}.{nonce}.tmp")
  coverage_published = False
  dump_published = False
  try:
    for path, data in ((dump_tmp, image), (coverage_tmp, coverage)):
      with open(path, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(coverage_tmp, coverage_path)
    coverage_published = True
    os.replace(dump_tmp, dump_path)
    dump_published = True
    dir_fd = os.open(base.parent, os.O_RDONLY)
    try:
      os.fsync(dir_fd)
    finally:
      os.close(dir_fd)
  finally:
    if coverage_published and not dump_published:
      try:
        coverage_path.unlink(missing_ok=True)
      except OSError:
        pass
    for path in (dump_tmp, coverage_tmp):
      try:
        path.unlink(missing_ok=True)
      except OSError:
        pass
  return str(dump_path), str(coverage_path)


def _probe_stock_application(panda: _GuardedPanda, bus: int, param: int, app_f181: bytes) -> tuple[bool | None, str]:
  try:
    panda._guard.check_external()
  except Exception:
    return None, "skipped_after_abort"
  try:
    panda.set_safety_mode(CarParams.SafetyModel.elm327, param)
    post = UdsClient(panda, EPS_TX, EPS_RX, bus, timeout=0.5, response_pending_timeout=1.0)
    if bytes(post.read_data_by_identifier(0xF181)) == app_f181:
      return True, "responding"
    return False, "bootloader_or_mismatch"
  except VehicleNotParkedError:
    return None, "aborted_during_probe"
  except Exception:
    if panda._guard._aborted_reason is not None:
      return None, "aborted_during_probe"
    return None, "unresponsive"


def run_eps_codeflash_dump(
  target: dict[str, Any],
  out_dir: Path,
  *,
  precheck_fn: Callable[[], tuple[bool, str]] | None = None,
  engaged_fn: Callable[[], bool] | None = None,
  progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
  payload = load_payload()
  app_f181 = bytes.fromhex(target["app_f181_hex"])
  arch = classify_eps_f181(app_f181)
  if arch["architecture"] != "single_cpu":
    raise CodeflashDumpError("CodeFlash dump requires SINGLE_CPU EPS identity.")
  if not target.get("routes"):
    raise CodeflashDumpError("No measured EPS diagnostic route. Run Scan ECUs + EPS first.")

  progress = progress_cb or (lambda _status: None)
  out_dir.mkdir(parents=True, exist_ok=True)
  cal_id = arch["calibration_ids"][0]
  stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
  base = out_dir / f"tacoma_{cal_id}_codeflash_{stamp}_{time.monotonic_ns() % 1_000_000_000:09d}"
  run_path = base.with_suffix(".run.json")
  report: dict[str, Any] = {
    "schema": "tacoma-single-cpu-eps-codeflash-acquisition-v1",
    "started_at": _utc_now(),
    "target": {"application_f181_hex": app_f181.hex(), "boot_f181_hex": EXPECTED_BOOT_F181.hex(), "routes": target["routes"]},
    "payload": {"sha256": PAYLOAD_SHA256, "size": len(payload), "source": "calvinpark/openpilot dump, byte-identical kaikozlov/ghidra_rh850 payload"},
    "stages": [],
    "result": {},
  }

  def save() -> None:
    with atomic_write(str(run_path), "w", overwrite=True) as f:
      json.dump(report, f, indent=2, sort_keys=True)
      f.flush()
      os.fsync(f.fileno())

  def stage(name: str, status: str, **detail) -> None:
    safe_detail = {k: v for k, v in detail.items() if k not in ("seed", "seed_hex", "key", "key_hex")}
    report["stages"].append({"at": _utc_now(), "name": name, "status": status, **safe_detail})
    save()
    progress({"stage": name, "status": status, **safe_detail})

  def is_safe() -> tuple[bool, str]:
    if engaged_fn is not None and engaged_fn():
      return False, "openpilot engaged"
    if precheck_fn is not None:
      return precheck_fn()
    return True, ""

  stock_responding: bool | None = None
  stock_recovery_state = "not_applicable"
  programming_attempted = False
  saved_result: dict[str, Any] | None = None
  save()
  try:
    if precheck_fn is not None:
      ok, reason = precheck_fn()
      if not ok:
        raise VehicleNotParkedError(reason)
    guard = _CodeflashStandstillGuard(is_safe_fn=is_safe, require_bus0_park=True)
    ledger = SecurityAccessLedger(out_dir / SECURITY_LOG_NAME)
    with direct_panda_lease() as raw_panda:
      for bus in range(3):
        raw_panda.set_canfd_auto(bus, False)
      panda = _GuardedPanda(raw_panda, guard)
      _initial_guard_sniff(panda, guard)
      stage("Park + Not Ready guard", "accepted")

      client, route, serial = _connect_application(panda, target)
      bus, param = route["bus"], route["param"]
      report["target"].update({"selected_route": route, "ecu_serial": serial})
      ledger.check_allowed(serial, app_f181)
      stage("Application identity + route", "accepted", bus=bus, elm327_param=param)

      try:
        programming_attempted = True
        boot = _enter_bootloader(client)
        stage("PROGRAMMING handoff + boot identity", "accepted")
        boot.diagnostic_session_control(SESSION_TYPE.DEFAULT)
        boot.diagnostic_session_control(SESSION_TYPE.EXTENDED_DIAGNOSTIC)
        boot.diagnostic_session_control(SESSION_TYPE.PROGRAMMING)
        _unlock_bootloader(boot, ledger, serial, app_f181)
        stage("Boot SecurityAccess", "accepted")

        variant, trigger = _upload_payload(boot, payload)
        report["uds_variant"] = variant
        stage("Authenticated RAM payload upload", "accepted", variant=variant)
        panda.can_clear(0xFFFF)
        _require_fresh_nrtd(panda, guard)
        isotp_send(panda, trigger, EPS_TX, bus=bus)
        stage("CodeFlash trigger", "sent")
        stream, spi_errors, elapsed = _collect_stream(panda, bus, progress)
      finally:
        if programming_attempted:
          if guard._aborted_reason is not None:
            stock_responding, stock_recovery_state = None, "skipped_after_abort"
          else:
            stock_responding, stock_recovery_state = _probe_stock_application(panda, bus, param, app_f181)

      status = "failed" if stream.conflicts else "complete" if stream.complete else "partial" if stream.unique_words else "empty"
      dump_path = ""
      coverage_path = ""
      if stream.unique_words:
        output_base = base if status == "complete" else base.with_name(f"partial_{base.name}")
        dump_path, coverage_path = _write_dump_pair(output_base, bytes(stream.image), bytes(stream.coverage))

      saved_result = {
        "status": status,
        "run_path": str(run_path),
        "dump_path": dump_path,
        "coverage_path": coverage_path,
        "expected_words": stream.expected_words,
        "unique_words": stream.unique_words,
        "duplicate_words": stream.duplicate_words,
        "conflicts": stream.conflicts,
        "raw_rx_frames": stream.raw_rx_frames,
        "spi_errors": spi_errors,
        "elapsed_s": round(elapsed, 3),
        "coverage_percent": round(stream.unique_words * 100.0 / stream.expected_words, 6),
        "sha256": hashlib.sha256(bytes(stream.image)).hexdigest() if stream.complete else None,
        "app_f181_hex": app_f181.hex(),
        "ecu_serial": serial,
        "stock_application_responding": stock_responding,
        "stock_recovery_state": stock_recovery_state,
      }
      report["result"] = saved_result
      report["finished_at"] = _utc_now()
      stage("CodeFlash stream", status, unique_words=stream.unique_words, expected_words=stream.expected_words,
            stock_application_responding=stock_responding, stock_recovery_state=stock_recovery_state)
      return saved_result
  except Exception as exc:
    detail = f"{type(exc).__name__}: {exc}"
    if programming_attempted and stock_responding is not True:
      state_text = {
        "bootloader_or_mismatch": "still in bootloader or unexpected identity",
        "unresponsive": "did not respond",
        "skipped_after_abort": "recovery probe skipped after safety abort",
        "aborted_during_probe": "recovery probe aborted by safety guard",
      }.get(stock_recovery_state, "state unknown")
      detail += f"; stock EPS application {state_text}, cycle ignition to restore stock operation"
    failed_result = dict(saved_result) if saved_result is not None else {}
    failed_result.update({
      "status": "failed",
      "run_path": str(run_path),
      "error": detail,
      "stock_application_responding": stock_responding,
      "stock_recovery_state": stock_recovery_state,
    })
    report["result"] = failed_result
    report["finished_at"] = _utc_now()
    try:
      stage("CodeFlash dump", "failed", detail=detail, stock_application_responding=stock_responding,
            stock_recovery_state=stock_recovery_state)
    except Exception:
      pass
    raise CodeflashDumpError(detail, result=failed_result) from exc
