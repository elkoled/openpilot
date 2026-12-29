from opendbc.can import CANPacker
from opendbc.car.toyota import toyotacan
from opendbc.car.toyota.tss3 import SIGNER_SID
from opendbc.car.toyota.values import CAR, DBC
from tools.scripts.car.analyze_tacoma_route import analyze_can_frames, classify_eps_f181, decode_tacoma_vin


def test_decode_tacoma_vin():
  gas = decode_tacoma_vin("3TYLB5JN4RT000001")
  assert gas["is_tacoma_n400"] is True
  assert gas["model_year"] == 2024
  assert gas["is_hybrid"] is False
  assert gas["is_manual"] is False

  hv = decode_tacoma_vin("3TMLC5LN6TT000003")
  assert hv["is_tacoma_n400"] is True
  assert hv["model_year"] == 2026
  assert hv["is_hybrid"] is True
  assert hv["is_manual"] is False

  mt = decode_tacoma_vin("3TYKE5JN3VT000004")
  assert mt["is_tacoma_n400"] is True
  assert mt["model_year"] == 2027
  assert mt["is_manual"] is True

  assert decode_tacoma_vin("3TMCZ5AN9PM000001")["is_tacoma_n400"] is False
  assert decode_tacoma_vin("3TYLB5JN4R")["is_tacoma_n400"] is False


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


def test_analyze_tacoma_gas_capture():
  packer = CANPacker(DBC[CAR.TOYOTA_TACOMA_TSS3]["pt"])
  frames = _make_base_frames(packer, include_control_result=True, include_signer=False, pre_relay_08a_bus0=True)
  report = analyze_can_frames(frames, car_vin="3TYLB5JN4RT000001", relay_open_ts_ns=10_000_000)
  assert report["checks"]["relay_open_verified"] is True
  assert report["checks"]["relay_isolated_08a_on_bus2_only"] is True
  assert report["checks"]["decoded_valid_gear_seen"] is True
  assert report["checks"]["bsm_3f6_on_bus2"] is True
  assert report["checks"]["radar_bus1_seen"] is True
  assert report["checks"]["stock_lta_seen"] is True
  assert report["checks"]["signer_responding"] is False
  assert report["ready_for_lateral_drive"] is False
  assert report["lta_stats"]["lta_active_frames"] == 5
  assert report["variant_signals"]["gears_ice_seen"] == [16]
  assert report["variant_signals"]["gears_hybrid_seen"] == []


def test_analyze_fail_closed_and_ready():
  packer = CANPacker(DBC[CAR.TOYOTA_TACOMA_TSS3]["pt"])

  # Without confirmed relay-open timestamp, readiness must stay False
  ready_frames = _make_base_frames(packer, include_control_result=True, include_signer=True, pre_relay_08a_bus0=True)
  r_no_relay = analyze_can_frames(ready_frames, car_vin="3TYLB5JN4RT000001", relay_open_ts_ns=None)
  assert r_no_relay["checks"]["relay_open_verified"] is False
  assert r_no_relay["ready_for_lateral_drive"] is False

  # Corrupt checksums on 0x081 must fail decoded check and zero_request_loss
  bad_cr = _make_base_frames(packer, include_control_result=True, corrupt_control_result=True, include_signer=True)
  r_bad_cr = analyze_can_frames(bad_cr, car_vin="3TYLB5JN4RT000001", relay_open_ts_ns=10_000_000)
  assert r_bad_cr["checks"]["control_result_081_decoded_on_bus0"] is False
  assert r_bad_cr["checks"]["zero_request_loss"] is False
  assert r_bad_cr["ready_for_lateral_drive"] is False

  # EPS inhibit must block readiness
  inhibit = _make_base_frames(packer, include_control_result=True, include_signer=True, eps_inhibit=1)
  r_inh = analyze_can_frames(inhibit, car_vin="3TYLB5JN4RT000001", relay_open_ts_ns=10_000_000)
  assert r_inh["checks"]["zero_eps_inhibit"] is False
  assert r_inh["ready_for_lateral_drive"] is False

  # Bogus 0x7A9 (wrong service ID) must NOT count as signer responding
  bogus_signer = _make_base_frames(packer, include_control_result=True, include_signer=False)
  addr, dat, src = packer.make_can_msg("SIGNER_RESPONSE", 0, {"SERVICE_ID": 0x10, "SIGNER_SEQUENCE": 1, "SIGNER_SEQUENCE_INVERTED": 0xFE, "STATUS": 0})
  bogus_signer.append((15_000_000, src, addr, dat))
  r_bogus = analyze_can_frames(bogus_signer, car_vin="3TYLB5JN4RT000001", relay_open_ts_ns=10_000_000)
  assert r_bogus["checks"]["signer_responding"] is False
  assert r_bogus["ready_for_lateral_drive"] is False

  # Corrupt 32-byte 0x081 paired with a truncated 24-byte 0x081 must still fail
  bad_cr_mixed = list(bad_cr) + [(20_000_000, 0, 0x081, packer.make_can_msg("CONTROL_RESULT", 0, {"REQUEST_LOSS": 0})[1][:24])]
  r_mixed = analyze_can_frames(bad_cr_mixed, car_vin="3TYLB5JN4RT000001", relay_open_ts_ns=10_000_000)
  assert r_mixed["checks"]["control_result_081_decoded_on_bus0"] is False
  assert r_mixed["ready_for_lateral_drive"] is False

  # Explicit invalid EPS angle status during LTA must invalidate cached angle and block readiness
  inv_eps = list(ready_frames)
  inv_eps.append((60_000_000, 0, 0x030, packer.make_can_msg("EPS_STATUS", 0, {"STEER_ANGLE_STATUS": 0, "STEER_ANGLE": 2.0})[1]))
  inv_eps.append((60_000_000, 2, 0x08A, packer.make_can_msg("CONTROL_REQUEST", 2, {"LATERAL_REQUEST_ID": 11})[1]))
  r_inv_eps = analyze_can_frames(inv_eps, car_vin="3TYLB5JN4RT000001", relay_open_ts_ns=10_000_000)
  assert r_inv_eps["checks"]["angle_agreement_ok"] is False
  assert r_inv_eps["ready_for_lateral_drive"] is False

  # Complete valid capture with real 4-fragment signer TX on bus 128 + confirmed relay open passes
  r_ok = analyze_can_frames(ready_frames, car_vin="3TYLB5JN4RT000001", relay_open_ts_ns=10_000_000)
  assert r_ok["checks"]["signer_responding"] is True
  assert r_ok["ready_for_lateral_drive"] is True


def test_classify_eps_f181_and_report():
  single_payload = b"\x018965F0401000\x00\x00\x00\x00"
  dual_payload = b"\x028965F3401200\x00\x00\x00\x008965F3402200\x00\x00\x00\x00"

  s = classify_eps_f181(single_payload)
  assert s["architecture"] == "single_cpu"
  assert s["cpu_count"] == 1
  assert s["calibration_ids"] == ["8965F0401000"]

  d = classify_eps_f181(dual_payload)
  assert d["architecture"] == "dual_cpu"
  assert d["cpu_count"] == 2
  assert d["calibration_ids"] == ["8965F3401200", "8965F3402200"]

  assert classify_eps_f181(b"\x01")["architecture"] == "unknown"

  r_fw = analyze_can_frames([], car_fw=[{"ecu": "eps", "fw_hex": single_payload.hex()}])
  assert r_fw["eps_architecture"]["architecture"] == "single_cpu"
  assert r_fw["eps_architecture"]["source"] == "carParams.carFw"

  r_manifest = analyze_can_frames([], manifest={"uds": {"ecus": {
    "eps_p5_bus0_obd0": {"ecu": "eps_p5", "dids": {"F181_app_sw": {"hex": dual_payload.hex()}}}
  }}})
  assert r_manifest["eps_architecture"]["architecture"] == "dual_cpu"
  assert r_manifest["eps_architecture"]["source"] == "manifest:eps_p5_bus0_obd0"
