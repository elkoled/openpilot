import json
import tempfile
import time
import unittest
from pathlib import Path

from opendbc.can import CANPacker
from opendbc.car.toyota import toyotacan
from opendbc.car.toyota.tss3 import SIGNER_SID
from opendbc.car.toyota.values import CAR, DBC
from openpilot.selfdrive.ui.tacoma_port_runner import TacomaPortRunner
from tools.scripts.car.analyze_tacoma_route import RELAY_SETTLE_NS, analyze_can_frames, classify_eps_f181, decode_tacoma_vin
from tools.scripts.car.collect_tacoma_port_data import _tx_addr_from_discovered_rx, partition_query_batches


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
      self.assertIn("SINGLE_CPU", snap["detail"])
      analysis_path = Path(snap["output_path"])
      self.assertTrue(analysis_path.is_file())
      saved = json.loads(analysis_path.read_text(encoding="utf-8"))
      self.assertEqual(saved["eps_architecture"]["architecture"], "single_cpu")


if __name__ == "__main__":
  unittest.main()
