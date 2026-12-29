import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from opendbc.can import CANPacker
from opendbc.car.structs import CarParams, CarState
from opendbc.car.toyota import toyotacan
from opendbc.car.toyota.tss3 import SIGNER_SID
from opendbc.car.toyota.values import CAR, DBC
from openpilot.selfdrive.ui.tacoma_port_runner import (
  TacomaPortRunner,
  _format_analysis_summary,
  check_can_scan_uds,
  get_tacoma_port_runner,
)
from tools.scripts.car.analyze_tacoma_route import (
  READY_FOR_LATERAL_CHECKS,
  RELAY_SETTLE_NS,
  analyze_can_frames,
  classify_eps_f181,
  decode_tacoma_vin,
  load_route_or_log,
)
from tools.scripts.car.collect_tacoma_port_data import (
  VehicleNotParkedError,
  _Bus0StandstillGuard,
  _tx_addr_from_discovered_rx,
  direct_panda_lease,
  partition_query_batches,
)


def _make_base_frames(
  packer,
  include_control_result=True,
  corrupt_control_result=False,
  include_signer=False,
  eps_inhibit=0,
  pre_relay_08a_bus0=False,
):
  frames = []
  if pre_relay_08a_bus0:
    addr, dat, _ = packer.make_can_msg("CONTROL_REQUEST", 0, {"LATERAL_REQUEST_ID": 0})
    frames.append((0, 0, addr, dat))

  for i in range(1, 6):
    ts = i * 10_000_000
    msgs = [
      ("EPS_STATUS", 0, {"STEER_ANGLE_STATUS": 1, "STEER_ANGLE": 2.0, "EPS_FAULT_INHIBIT": eps_inhibit}),
      ("STEER_ANGLE_SENSOR", 0, {"STEER_ANGLE": 2.0}),
      ("WHEEL_SPEEDS", 0, {"WHEEL_SPEED_FL": 50.0, "WHEEL_SPEED_FR": 50.0, "WHEEL_SPEED_RL": 50.0, "WHEEL_SPEED_RR": 50.0}),
      ("BRAKE_MODULE", 0, {"BRAKE_PRESSED": 0}),
      ("GAS_PEDAL", 0, {"GAS_PEDAL_USER": 0.0}),
      ("GEAR_PACKET", 0, {"GEAR": 16}),
      ("CONTROL_REQUEST", 2, {"LATERAL_REQUEST_ID": 11}),
      ("BSM", 2, {"L_ADJACENT": 0, "R_ADJACENT": 1}),
    ]
    if include_control_result:
      msgs.append(("CONTROL_RESULT", 0, {"REQUEST_LOSS": 0}))
    for name, bus, vals in msgs:
      addr, dat, src = packer.make_can_msg(name, bus, vals)
      if name == "CONTROL_RESULT" and corrupt_control_result:
        b = bytearray(dat)
        b[7] ^= 0xFF
        dat = bytes(b)
      frames.append((ts, src, addr, dat))
    # Radar track on bus 1 (64 bytes per toyota_tss3_radar.py)
    frames.append((ts, 1, 0x180, bytes(64)))

    if include_signer:
      seq = 0x20 + i  # exercises both high and low sequence nibbles
      for addr, dat, _bus in toyotacan.create_tss3_signer_requests(packer, 0, seq, bytes(28)):
        # Panda echoes transmitted frames on bus + 128 (0x80)
        frames.append((ts, 128, addr, dat))
      addr, dat, src = packer.make_can_msg("SIGNER_RESPONSE", 0, {
        "SERVICE_ID": SIGNER_SID,
        "SIGNER_SEQUENCE": seq,
        "SIGNER_SEQUENCE_INVERTED": seq ^ 0xFF,
        "STATUS": 0,
      })
      frames.append((ts + 5_000_000, src, addr, dat))
  return frames


class TestTacomaTools(unittest.TestCase):
  def test_decode_tacoma_vin(self):
    gas = decode_tacoma_vin("3TYLB5JN4RT000001")
    self.assertTrue(gas["is_tacoma_n400"])
    self.assertEqual(gas["model_year"], 2024)
    self.assertFalse(gas["is_hybrid"])
    self.assertFalse(gas["is_manual"])

    hv = decode_tacoma_vin("3TMLC5LN6TT000003")
    self.assertTrue(hv["is_tacoma_n400"])
    self.assertEqual(hv["model_year"], 2026)
    self.assertTrue(hv["is_hybrid"])
    self.assertFalse(hv["is_manual"])

    mt = decode_tacoma_vin("3TYKE5JN3VT000004")
    self.assertTrue(mt["is_tacoma_n400"])
    self.assertEqual(mt["model_year"], 2027)
    self.assertTrue(mt["is_manual"])

    self.assertFalse(decode_tacoma_vin("3TMCZ5AN9PM000001")["is_tacoma_n400"])
    self.assertFalse(decode_tacoma_vin("3TYLB5JN4R")["is_tacoma_n400"])

  def test_analyze_tacoma_gas_capture(self):
    packer = CANPacker(DBC[CAR.TOYOTA_TACOMA_TSS3]["pt"])
    frames = _make_base_frames(packer, include_control_result=True, include_signer=False, pre_relay_08a_bus0=True)
    report = analyze_can_frames(frames, car_vin="3TYLB5JN4RT000001", relay_open_ts_ns=10_000_000)
    self.assertTrue(report["checks"]["relay_open_verified"])
    self.assertTrue(report["checks"]["relay_isolated_08a_on_bus2_only"])
    self.assertTrue(report["checks"]["decoded_valid_gear_seen"])
    self.assertTrue(report["checks"]["bsm_3f6_on_bus2"])
    self.assertTrue(report["checks"]["radar_bus1_seen"])
    self.assertTrue(report["checks"]["stock_lta_seen"])
    self.assertFalse(report["checks"]["signer_responding"])
    self.assertFalse(report["ready_for_lateral_drive"])
    self.assertEqual(report["lta_stats"]["lta_active_frames"], 5)
    self.assertEqual(report["variant_signals"]["gears_ice_seen"], [16])
    self.assertEqual(report["variant_signals"]["gears_hybrid_seen"], [])

  def test_analyze_fail_closed_and_ready(self):
    packer = CANPacker(DBC[CAR.TOYOTA_TACOMA_TSS3]["pt"])

    # Without confirmed relay-open timestamp, readiness must stay False
    ready_frames = _make_base_frames(packer, include_control_result=True, include_signer=True, pre_relay_08a_bus0=True)
    r_no_relay = analyze_can_frames(ready_frames, car_vin="3TYLB5JN4RT000001", relay_open_ts_ns=None)
    self.assertFalse(r_no_relay["checks"]["relay_open_verified"])
    self.assertFalse(r_no_relay["ready_for_lateral_drive"])

    # Corrupt checksums on 0x081 must fail decoded check and zero_request_loss
    bad_cr = _make_base_frames(packer, include_control_result=True, corrupt_control_result=True, include_signer=True)
    r_bad_cr = analyze_can_frames(bad_cr, car_vin="3TYLB5JN4RT000001", relay_open_ts_ns=10_000_000)
    self.assertFalse(r_bad_cr["checks"]["control_result_081_decoded_on_bus0"])
    self.assertFalse(r_bad_cr["checks"]["zero_request_loss"])
    self.assertFalse(r_bad_cr["ready_for_lateral_drive"])

    # EPS inhibit must block readiness
    inhibit = _make_base_frames(packer, include_control_result=True, include_signer=True, eps_inhibit=1)
    r_inh = analyze_can_frames(inhibit, car_vin="3TYLB5JN4RT000001", relay_open_ts_ns=10_000_000)
    self.assertFalse(r_inh["checks"]["zero_eps_inhibit"])
    self.assertFalse(r_inh["ready_for_lateral_drive"])

    # Bogus 0x7A9 (wrong service ID) must NOT count as signer responding
    bogus_signer = _make_base_frames(packer, include_control_result=True, include_signer=False)
    addr, dat, src = packer.make_can_msg("SIGNER_RESPONSE", 0, {"SERVICE_ID": 0x10, "SIGNER_SEQUENCE": 1, "SIGNER_SEQUENCE_INVERTED": 0xFE, "STATUS": 0})
    bogus_signer.append((15_000_000, src, addr, dat))
    r_bogus = analyze_can_frames(bogus_signer, car_vin="3TYLB5JN4RT000001", relay_open_ts_ns=10_000_000)
    self.assertFalse(r_bogus["checks"]["signer_responding"])
    self.assertFalse(r_bogus["ready_for_lateral_drive"])

    # Corrupt 32-byte 0x081 paired with a truncated 24-byte 0x081 must still fail
    bad_cr_mixed = list(bad_cr) + [(20_000_000, 0, 0x081, packer.make_can_msg("CONTROL_RESULT", 0, {"REQUEST_LOSS": 0})[1][:24])]
    r_mixed = analyze_can_frames(bad_cr_mixed, car_vin="3TYLB5JN4RT000001", relay_open_ts_ns=10_000_000)
    self.assertFalse(r_mixed["checks"]["control_result_081_decoded_on_bus0"])
    self.assertFalse(r_mixed["ready_for_lateral_drive"])

    # Explicit invalid EPS angle status during LTA must invalidate cached angle and block readiness
    inv_eps = list(ready_frames)
    inv_eps.append((60_000_000, 0, 0x030, packer.make_can_msg("EPS_STATUS", 0, {"STEER_ANGLE_STATUS": 0, "STEER_ANGLE": 2.0})[1]))
    inv_eps.append((60_000_000, 2, 0x08A, packer.make_can_msg("CONTROL_REQUEST", 2, {"LATERAL_REQUEST_ID": 11})[1]))
    r_inv_eps = analyze_can_frames(inv_eps, car_vin="3TYLB5JN4RT000001", relay_open_ts_ns=10_000_000)
    self.assertFalse(r_inv_eps["checks"]["angle_agreement_ok"])
    self.assertFalse(r_inv_eps["ready_for_lateral_drive"])

    # Complete valid capture with real 4-fragment signer TX on bus 128 + confirmed relay open passes
    r_ok = analyze_can_frames(ready_frames, car_vin="3TYLB5JN4RT000001", relay_open_ts_ns=10_000_000)
    self.assertTrue(r_ok["checks"]["signer_responding"])
    self.assertTrue(r_ok["ready_for_lateral_drive"])

    # Relay malfunction fault must fail readiness even when 0x08A only appears on bus 2
    r_fault = analyze_can_frames(ready_frames, car_vin="3TYLB5JN4RT000001", relay_open_ts_ns=10_000_000, relay_malfunction_seen=True)
    self.assertFalse(r_fault["checks"]["no_relay_malfunction"])
    self.assertFalse(r_fault["ready_for_lateral_drive"])

  def test_relay_intervals_settle_and_trailing_nooutput(self):
    packer = CANPacker(DBC[CAR.TOYOTA_TACOMA_TSS3]["pt"])
    offset = 2_000_000_000
    base = [(ts + offset, bus, addr, dat) for ts, bus, addr, dat in _make_base_frames(packer, include_control_result=True, include_signer=True)]
    addr_08a, dat_08a, _ = packer.make_can_msg("CONTROL_REQUEST", 0, {"LATERAL_REQUEST_ID": 0})
    # One in-flight bus-0 0x08A during the 1 s settle window and trailing bus-0 0x08A after relay closes (noOutput)
    base.append((1_200_000_000, 0, addr_08a, dat_08a))
    base.append((3_500_000_000, 0, addr_08a, dat_08a))
    r = analyze_can_frames(
      base,
      car_vin="3TYLB5JN4RT000001",
      relay_open_intervals=[(1_000_000_000, 3_000_000_000)],
      relay_settle_ns=RELAY_SETTLE_NS,
    )
    self.assertTrue(r["checks"]["relay_isolated_08a_on_bus2_only"])
    self.assertTrue(r["ready_for_lateral_drive"])

  def test_classify_eps_f181_and_report(self):
    single_payload = b"\x018965F0401000\x00\x00\x00\x00"
    dual_payload = b"\x028965F3401200\x00\x00\x00\x008965F3402200\x00\x00\x00\x00"
    bad_non_ascii_second = b"\x028965F3401200\x00\x00\x00\x00\xff\xfe\xfd\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"

    s = classify_eps_f181(single_payload)
    self.assertEqual(s["architecture"], "single_cpu")
    self.assertEqual(s["cpu_count"], 1)
    self.assertEqual(s["calibration_ids"], ["8965F0401000"])

    d = classify_eps_f181(dual_payload)
    self.assertEqual(d["architecture"], "dual_cpu")
    self.assertEqual(d["cpu_count"], 2)
    self.assertEqual(d["calibration_ids"], ["8965F3401200", "8965F3402200"])

    for malformed in (b"\x01", b"\x01X", b"\x01A", bad_non_ascii_second, b"\x03" + b"8965F0401000\x00\x00\x00\x00" * 3):
      with self.subTest(malformed=malformed):
        self.assertEqual(classify_eps_f181(malformed)["architecture"], "unknown")

    # KWP EPS carFw entry must be ignored in favor of 22 F1 81 entry
    r_fw = analyze_can_frames([], car_fw=[
      {"ecu": "eps", "fw_hex": dual_payload.hex(), "request": ["1a8801"]},
      {"ecu": "eps", "fw_hex": single_payload.hex(), "request": ["1003", "22f181"]},
    ])
    self.assertEqual(r_fw["eps_architecture"]["architecture"], "single_cpu")
    self.assertEqual(r_fw["eps_architecture"]["source"], "carParams.carFw")

    # Earlier unknown manifest record must not mask a later valid EPS record
    r_manifest = analyze_can_frames([], manifest={"uds": {"ecus": {
      "eps_p5_bus0_obd0": {"ecu": "eps_p5", "dids": {"F181_app_sw": {"hex": "0158"}}},
      "eps_p5_bus1_obd1": {"ecu": "eps_p5", "dids": {"F181_app_sw": {"hex": dual_payload.hex()}}},
    }}})
    self.assertEqual(r_manifest["eps_architecture"]["architecture"], "dual_cpu")
    self.assertEqual(r_manifest["eps_architecture"]["source"], "manifest:eps_p5_bus1_obd1")

  def test_collector_subaddr_batching_and_discovery(self):
    batches = partition_query_batches([(0x7A1, None), (0x750, 0x6D), (0x7B0, None), (0x750, 0x0F)])
    self.assertEqual(batches[0], [(0x7A1, None), (0x7B0, None)])
    self.assertEqual(batches[1:], [[(0x750, 0x6D)], [(0x750, 0x0F)]])
    self.assertEqual(_tx_addr_from_discovered_rx(0x7A9), 0x7A1)
    self.assertIsNone(_tx_addr_from_discovered_rx(0x18DAF113))

  def test_tacoma_port_runner_uds_census_and_analyze(self):
    single_payload = b"\x018965F0401000\x00\x00\x00\x00"
    fake_uds = {
      "vin": {"obd_1": {"addr": "0x7e8", "bus": 1, "vin": "3TYLB5JN4RT000001"}},
      "ecus": {"eps_p5_bus0_obd0": {"ecu": "eps_p5", "dids": {"F181_app_sw": {"hex": single_payload.hex()}}}},
      "dtcs": {"eps_p5_bus0_obd0": []},
      "eps_cpu_summary": {"eps_p5_bus0_obd0": classify_eps_f181(single_payload)},
    }
    fake_census = {
      "duration_s": 1.0,
      "frames": [
        {"bus": 0, "addr": "0x3bf", "addr_int": 0x3BF, "lens": [8], "hz": 1.0},
        {"bus": 2, "addr": "0x3f6", "addr_int": 0x3F6, "lens": [8], "hz": 10.0},
        {"bus": 2, "addr": "0x8a", "addr_int": 0x08A, "lens": [32], "hz": 50.0},
      ],
    }

    with tempfile.TemporaryDirectory() as td:
      out_dir = Path(td) / "port"
      realdata_dir = Path(td) / "realdata"
      runner = TacomaPortRunner(out_dir=out_dir, realdata_dir=realdata_dir)

      self.assertTrue(runner.start_uds_scan(uds_fn=lambda: fake_uds))
      deadline = time.monotonic() + 3.0
      while runner.snapshot()["busy"] and time.monotonic() < deadline:
        time.sleep(0.01)
      snap = runner.snapshot()
      self.assertFalse(snap["busy"])
      self.assertTrue(snap["done"])
      self.assertIn("SINGLE_CPU", snap["detail"])
      self.assertIn("8965F0401000", snap["detail"])
      self.assertIn("3TYLB5JN4RT000001", snap["detail"])

      self.assertTrue(runner.start_can_capture(1.0, census_fn=lambda _d: fake_census))
      deadline = time.monotonic() + 3.0
      while runner.snapshot()["busy"] and time.monotonic() < deadline:
        time.sleep(0.01)
      snap = runner.snapshot()
      self.assertTrue(snap["done"])
      self.assertIn("gas 0x3BF", snap["detail"])
      self.assertIn("BSM: yes", snap["detail"])

      self.assertTrue(runner.start_analyze())
      deadline = time.monotonic() + 3.0
      while runner.snapshot()["busy"] and time.monotonic() < deadline:
        time.sleep(0.01)
      snap = runner.snapshot()
      self.assertTrue(snap["done"])
      analysis_path = Path(snap["output_path"])
      self.assertTrue(analysis_path.is_file())
      # Separate UDS and CAN manifests must not cross-contaminate each other
      self.assertEqual(len(list(out_dir.glob("*.manifest.json"))), 2)

  def test_uds_parked_guards_and_bus0_monitor(self):
    packer = CANPacker(DBC[CAR.TOYOTA_TACOMA_TSS3]["pt"])

    # Empty bus must fail closed on require_initial_confirmation()
    empty_guard = _Bus0StandstillGuard(require_bus0_park=True)
    with self.assertRaises(VehicleNotParkedError):
      empty_guard.require_initial_confirmation()

    # Bus-0 wire monitor allows 0 kph + Park and satisfies initial confirmation
    guard = _Bus0StandstillGuard(require_bus0_park=True)
    ws_addr, ws_dat, _ = packer.make_can_msg("WHEEL_SPEEDS", 0, {
      "WHEEL_SPEED_FL": 0.0, "WHEEL_SPEED_FR": 0.0, "WHEEL_SPEED_RL": 0.0, "WHEEL_SPEED_RR": 0.0,
    })
    gp_addr, gp_dat, _ = packer.make_can_msg("GEAR_PACKET", 0, {"GEAR": 128})
    guard.check_frames([(ws_addr, ws_dat, 0), (gp_addr, gp_dat, 0)])
    guard.require_initial_confirmation()

    # Moving frame followed by stopped frame in the same batch must STILL abort and latch
    ws_m_addr, ws_m_dat, _ = packer.make_can_msg("WHEEL_SPEEDS", 0, {
      "WHEEL_SPEED_FL": 5.0, "WHEEL_SPEED_FR": 5.0, "WHEEL_SPEED_RL": 5.0, "WHEEL_SPEED_RR": 5.0,
    })
    with self.assertRaises(VehicleNotParkedError):
      guard.check_frames([(ws_m_addr, ws_m_dat, 0), (ws_addr, ws_dat, 0)])
    with self.assertRaises(VehicleNotParkedError):
      guard.check_aborted()

    # Wheel-speed fault flag set even at 0.0 kph must abort immediately
    ws_flt_addr, ws_flt_dat, _ = packer.make_can_msg("WHEEL_SPEEDS", 0, {
      "WHEEL_SPEED_FL": 0.0, "WHEEL_SPEED_FR": 0.0, "WHEEL_SPEED_RL": 0.0, "WHEEL_SPEED_RR": 0.0,
      "WHEEL_SPEED_FL_FAULT": 1,
    })
    with self.assertRaises(VehicleNotParkedError):
      _Bus0StandstillGuard().check_frames([(ws_flt_addr, ws_flt_dat, 0)])

    # Stale Park gear (>3s old) must abort even if wheel speed is fresh
    stale_guard = _Bus0StandstillGuard(require_bus0_park=True)
    stale_guard.check_frames([(ws_addr, ws_dat, 0), (gp_addr, gp_dat, 0)])
    stale_guard._last_gear_mono = time.monotonic() - 4.0
    with self.assertRaises(VehicleNotParkedError):
      stale_guard.check_external()

    # Non-Park gas gear (0x3BF Drive=16) aborts immediately
    gp_d_addr, gp_d_dat, _ = packer.make_can_msg("GEAR_PACKET", 0, {"GEAR": 16})
    with self.assertRaises(VehicleNotParkedError):
      _Bus0StandstillGuard().check_frames([(gp_d_addr, gp_d_dat, 0)])

    # Non-Park hybrid gear (0x127 Drive=3) aborts immediately
    gh_d_addr, gh_d_dat, _ = packer.make_can_msg("GEAR_PACKET_HYBRID", 0, {"GEAR": 3})
    with self.assertRaises(VehicleNotParkedError):
      _Bus0StandstillGuard().check_frames([(gh_d_addr, gh_d_dat, 0)])

    # UI check_can_scan_uds uses real CarParams.brand and fails closed on MOCK, stale carState, Drive, and engaged
    def make_ui(*, offroad=False, engaged=False, brand="toyota", recv_cs=True, recv_cp=True,
                alive=True, valid=True, standstill=True, v_ego=0.0, gear=CarState.GearShifter.park):
      cp = CarParams.new_message(brand=brand)
      class FakeSM:
        def __init__(self):
          self.data = {
            "carParams": cp,
            "carState": SimpleNamespace(standstill=standstill, vEgo=v_ego, gearShifter=gear),
          }
          self.alive = {"carState": alive}
          self.valid = {"carState": valid}

        def __getitem__(self, k):
          return self.data[k]

      return SimpleNamespace(
        engaged=engaged,
        is_offroad=lambda: offroad,
        received_since_started=lambda s: recv_cs if s == "carState" else recv_cp,
        sm=FakeSM(),
      )

    self.assertTrue(check_can_scan_uds(make_ui(offroad=True))[0])
    self.assertTrue(check_can_scan_uds(make_ui(offroad=False, brand="toyota"))[0])
    self.assertFalse(check_can_scan_uds(make_ui(engaged=True))[0])
    self.assertFalse(check_can_scan_uds(make_ui(brand="mock"))[0])
    self.assertFalse(check_can_scan_uds(make_ui(recv_cs=False))[0])
    self.assertFalse(check_can_scan_uds(make_ui(alive=False))[0])
    self.assertFalse(check_can_scan_uds(make_ui(valid=False))[0])
    self.assertFalse(check_can_scan_uds(make_ui(standstill=False, v_ego=0.0))[0])
    self.assertFalse(check_can_scan_uds(make_ui(gear=CarState.GearShifter.drive))[0])

  def test_direct_panda_lease_exclusivity_and_cleanup_errors(self):
    import tools.scripts.car.collect_tacoma_port_data as mod

    with tempfile.TemporaryDirectory() as td:
      td_path = Path(td)
      lease_path = td_path / "lease"
      lock_path = td_path / "lease.lock"
      hold_path = td_path / "hold"

      # Existing live PID in lease file must block acquisition
      lease_path.write_text(f"{os.getpid()} foreign-holder\n", encoding="utf-8")
      with (
        mock.patch.object(mod, "DIRECT_PANDA_LEASE_PATH", lease_path),
        mock.patch.object(mod, "DIRECT_PANDA_LEASE_LOCK_PATH", lock_path),
        mock.patch.object(mod, "TACOMA_SCAN_OFFROAD_HOLD_PATH", hold_path),
        mock.patch.object(mod, "_matching_pids", return_value=[]),
        mock.patch.object(mod, "card_is_running", return_value=False),
      ):
        with self.assertRaisesRegex(RuntimeError, "already holds"):
          with direct_panda_lease():
            pass

      # Cleanup failure (set_safety_mode failing) must raise rather than succeed silently
      lease_path.unlink()

      class FailingCleanupPanda:
        @staticmethod
        def wait_for_panda(_s, timeout=3):
          return True

        def __init__(self, cli=False):
          self.closed = False

        def set_obd(self, _enabled):
          pass

        def set_safety_mode(self, _mode):
          raise RuntimeError("SPI write failed")

        def close(self):
          self.closed = True

      with (
        mock.patch.object(mod, "DIRECT_PANDA_LEASE_PATH", lease_path),
        mock.patch.object(mod, "DIRECT_PANDA_LEASE_LOCK_PATH", lock_path),
        mock.patch.object(mod, "TACOMA_SCAN_OFFROAD_HOLD_PATH", hold_path),
        mock.patch.object(mod, "_matching_pids", return_value=[]),
        mock.patch.object(mod, "card_is_running", return_value=False),
        mock.patch.dict("sys.modules", {"panda": SimpleNamespace(Panda=FailingCleanupPanda)}),
      ):
        with self.assertRaisesRegex(RuntimeError, "Panda restore failed"):
          with direct_panda_lease():
            pass

        # Cleanup failure must ALSO surface when the body itself raises (e.g. movement abort)
        with self.assertRaisesRegex(RuntimeError, "Panda restore failed"):
          with direct_panda_lease():
            raise VehicleNotParkedError("moved")

  def test_runner_singleton_wizard_errors_pairing_and_check_counts(self):
    self.assertIs(get_tacoma_port_runner(), get_tacoma_port_runner())

    # Summary must count all 14 READY_FOR_LATERAL_CHECKS (never '0 checks open' when not ready)
    checks = dict.fromkeys(READY_FOR_LATERAL_CHECKS, True)
    checks["zero_request_loss"] = False
    summary = _format_analysis_summary({
      "vin": {"vin": "3TYLB5JN4RT000001", "is_tacoma_n400": True, "model_year": 2024, "powertrain": "2.4L"},
      "eps_architecture": {"architecture": "single_cpu", "calibration_ids": ["8965F0401000"]},
      "checks": checks,
      "ready_for_lateral_drive": False,
    })
    self.assertIn("CAPTURE ONLY (1 checks open)", summary)

    with tempfile.TemporaryDirectory() as td:
      out_dir = Path(td) / "port"
      realdata_dir = Path(td) / "realdata"
      out_dir.mkdir()
      route_dir = realdata_dir / "2026-12-29--12-00-00--0"
      route_dir.mkdir(parents=True)

      # Older .can.zst must NOT shadow newer realdata/<route>/rlog.zst or merge unrelated manifest
      old_can = out_dir / "tacoma_old.can.zst"
      old_can.write_bytes(b"old")
      os.utime(old_can, (1000, 1000))

      other_manifest = out_dir / "tacoma_other_truck.manifest.json"
      other_manifest.write_text("{corrupt json", encoding="utf-8")
      os.utime(other_manifest, (1500, 1500))

      new_rlog = route_dir / "rlog.zst"
      new_rlog.write_bytes(b"rlog")
      os.utime(new_rlog, (2000, 2000))

      runner = TacomaPortRunner(out_dir=out_dir, realdata_dir=realdata_dir)
      kind, target = runner._find_latest_target()
      self.assertEqual(kind, "log")
      self.assertEqual(target, new_rlog)

      # Fake wizard stop error must surface as error=True, done=False
      class FailingWizard:
        can_path = out_dir / "wiz.can.zst"

        def stop(self):
          return self.can_path, 5, "disk full"

        def status(self):
          return {"step_idx": 0, "total": 10, "step_id": "s", "desc": "d", "active": False, "packets": 5, "error": "disk full"}

      runner._wizard = FailingWizard()
      runner.close()  # close must NOT tear down active wizard
      self.assertIsNotNone(runner._wizard)
      runner.wizard_finish(block=True)
      snap = runner.snapshot()
      self.assertTrue(snap["error"])
      self.assertFalse(snap["done"])
      self.assertIn("disk full", snap["detail"])

      # Zero-packet wizard must report an error instead of saved
      class EmptyWizard:
        can_path = out_dir / "empty.can.zst"

        def stop(self):
          return self.can_path, 0, None

        def status(self):
          return {"step_idx": 0, "total": 10, "step_id": "s", "desc": "d", "active": False, "packets": 0, "error": None}

      runner._wizard = EmptyWizard()
      runner.wizard_finish(block=True)
      snap = runner.snapshot()
      self.assertTrue(snap["error"])
      self.assertFalse(snap["done"])
      self.assertIn("No CAN frames", snap["title"])

      # Corrupt, invalid UTF-8, non-dict, null-uds, and numeric-VIN sibling manifests must not crash
      import zstandard as zstd
      zst_path = out_dir / "corrupt_sibling.can.zst"
      zst_path.write_bytes(zstd.ZstdCompressor().compress(b""))
      sib_manifest = out_dir / "corrupt_sibling.manifest.json"
      for bad_bytes in (b"{corrupt json", b"\xff\xfe\xfd", b"[]", b"null"):
        sib_manifest.write_bytes(bad_bytes)
        frames, vin, _fw, _rel, man, _rm = load_route_or_log(str(zst_path))
        self.assertEqual(frames, [])
        self.assertEqual(vin, "")
        self.assertIsNone(man)
      for weird_dict in (b'{"uds": null}', b'{"uds": {"vin": {"a": {"vin": 12345}}, "ecus": null}}'):
        sib_manifest.write_bytes(weird_dict)
        frames, vin, _fw, _rel, man, _rm = load_route_or_log(str(zst_path))
        self.assertEqual(vin, "")
        rep = analyze_can_frames(frames, car_vin=vin, manifest=man)
        self.assertEqual(rep["eps_architecture"]["architecture"], "unknown")


if __name__ == "__main__":
  unittest.main()
