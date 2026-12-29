#!/usr/bin/env python3
"""Analyze a captured Tacoma rlog, route, or .can.zst and print a porting readiness report."""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from opendbc.can import CANParser
from opendbc.car.toyota.tss3 import SIGNER_SID, SIGNER_TIMEOUT_NS
from opendbc.car.toyota.values import CAR, DBC
from opendbc.car.vin import VIN_UNKNOWN, is_valid_vin

TACOMA_VIN_RE = re.compile(r"^(3TM|3TY)([A-HJ-NPR-Z0-9])([A-HJ-NPR-Z0-9])([A-HJ-NPR-Z0-9])([A-HJ-NPR-Z0-9])(N)([0-9X])([RSTV])[A-HJ-NPR-Z0-9]{7}$")

VIN_MY_MAP = {"R": 2024, "S": 2025, "T": 2026, "V": 2027}
VIN_PLANT_MAP = {"3TM": "Baja California (TMMBC)", "3TY": "Guanajuato (TMMGT)"}
VIN_PT_MAP = {
  "B": "2.4L Turbo 8AT (278 hp)",
  "D": "2.4L Turbo 8AT (228 hp SR)",
  "C": "i-FORCE MAX Hybrid 8AT",
  "F": "i-FORCE MAX Hybrid 8AT",
  "E": "2.4L Turbo 6MT Manual",
}
VIN_CAB_MAP = {"J": "XtraCab", "K": "Double Cab (<6000 lb GVWR)", "L": "Double Cab (>6000 lb GVWR)"}

VALID_HYBRID_GEARS = {0, 1, 2, 3, 4}
VALID_ICE_GEARS = {16, 32, 64, 128}
RADAR_BUS1_ADDRS = tuple(range(0x180, 0x186))
ANGLE_FRESHNESS_NS = 100_000_000
SIGNER_FRAG_GAP_NS = 20_000_000
STRICT_DLC_BY_ADDR = {0x025: 32, 0x030: 32, 0x081: 32, 0x08A: 32}

KEY_TSS3_IDS: dict[int, tuple[int, int, str]] = {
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
  0x777: (128, 8, "SIGNER_REQUEST_TX"),
  0x7A9: (0, 8, "SIGNER_RESPONSE"),
}


def decode_tacoma_vin(vin: str) -> dict:
  m = TACOMA_VIN_RE.match(vin or "")
  if not m:
    return {"vin": vin, "is_tacoma_n400": False}
  wmi, cab, pt, _body, _drv, _series, _chk, my_code = m.groups()
  return {
    "vin": vin,
    "is_tacoma_n400": True,
    "model_year": VIN_MY_MAP.get(my_code),
    "plant": VIN_PLANT_MAP.get(wmi, wmi),
    "cab": VIN_CAB_MAP.get(cab, cab),
    "powertrain": VIN_PT_MAP.get(pt, f"unknown ({pt})"),
    "is_hybrid": pt in ("C", "F"),
    "is_manual": pt == "E",
  }


def classify_eps_f181(payload: bytes) -> dict:
  """Classify Toyota EPS 22 F1 81 reply as single-CPU (\\x01) or dual-CPU (\\x02)."""
  if len(payload) < 2:
    return {"cpu_count": None, "architecture": "unknown", "calibration_ids": [], "raw_hex": payload.hex()}

  count = payload[0]
  body = payload[1:]
  if len(body) >= 16 and len(body) % 16 == 0:
    chunks = [body[i:i + 16] for i in range(0, len(body), 16)]
  else:
    chunks = [body]
  cal_ids = [c.rstrip(b"\x00 ").decode("ascii", errors="replace").strip() for c in chunks]
  cal_ids = [c for c in cal_ids if c]

  if count == 1 and len(cal_ids) == 1:
    arch = "single_cpu"
  elif count == 2 and len(cal_ids) == 2:
    arch = "dual_cpu"
  else:
    arch = "unknown"

  return {
    "cpu_count": count,
    "architecture": arch,
    "calibration_ids": cal_ids,
    "raw_hex": payload.hex(),
  }


def _extract_eps_architecture(car_fw: list[dict] | None, manifest: dict | None) -> dict:
  for fw in car_fw or []:
    if str(fw.get("ecu", "")).lower() == "eps" and fw.get("fw_hex"):
      try:
        res = classify_eps_f181(bytes.fromhex(fw["fw_hex"]))
        if res["architecture"] != "unknown":
          return {**res, "source": "carParams.carFw"}
      except ValueError:
        pass
  for key, rec in (manifest or {}).get("uds", {}).get("ecus", {}).items():
    if not isinstance(rec, dict):
      continue
    if rec.get("ecu") in ("eps_p5", "eps_p6_29bit"):
      f181 = rec.get("dids", {}).get("F181_app_sw", {})
      if f181.get("hex"):
        try:
          res = classify_eps_f181(bytes.fromhex(f181["hex"]))
          return {**res, "source": f"manifest:{key}"}
        except ValueError:
          pass
  return {"cpu_count": None, "architecture": "unknown", "calibration_ids": [], "source": "none"}


def analyze_can_frames(
  frames: list[tuple[int, int, int, bytes]],
  car_vin: str = "",
  car_fw: list[dict] | None = None,
  relay_open_ts_ns: int | None = None,
  manifest: dict | None = None,
) -> dict:
  """Analyze (log_mono_time_ns, bus, addr, data) frames and return a fail-closed readiness report."""
  counts: dict[tuple[int, int], int] = defaultdict(int)
  post_counts: dict[tuple[int, int], int] = defaultdict(int)
  lens: dict[tuple[int, int], set[int]] = defaultdict(set)
  post_lens: dict[tuple[int, int], set[int]] = defaultdict(set)
  min_t: int | None = None
  max_t: int | None = None

  dbc_name = DBC[CAR.TOYOTA_TACOMA_TSS3]["pt"]
  pt_parser = CANParser(dbc_name, [
    ("EPS_STATUS", float("nan")),
    ("STEER_ANGLE_SENSOR", float("nan")),
    ("CONTROL_RESULT", float("nan")),
    ("BRAKE_MODULE", float("nan")),
    ("GAS_PEDAL", float("nan")),
    ("GEAR_PACKET_HYBRID", float("nan")),
    ("GEAR_PACKET", float("nan")),
    ("CRUISE_BUTTONS", float("nan")),
    ("SIGNER_RESPONSE", float("nan")),
  ], 0)
  cam_parser = CANParser(dbc_name, [
    ("CONTROL_REQUEST", float("nan")),
    ("BSM", float("nan")),
    ("LKAS_HUD", float("nan")),
  ], 2)

  lta_active_frames = 0
  lta_stale_angle_frames = 0
  angle_diffs: list[float] = []
  eps_decoded_frames = 0
  eps_valid_angle_frames = 0
  eps_inhibit_frames = 0
  sas_decoded_frames = 0
  control_result_decoded_frames = 0
  request_loss_frames = 0
  signer_ok_frames = 0
  # Reconstruct full 8-bit sequence from 0x777 frag 2 (0xA0|low) and frag 3 (0xB0|high)
  pending_low_nibble: tuple[int, int] | None = None
  signer_req_timestamps: dict[int, int] = {}
  gears_hybrid: set[int] = set()
  gears_ice: set[int] = set()
  by_ts: dict[int, list[tuple[int, bytes, int]]] = defaultdict(list)

  for ts, bus, addr, data in frames:
    if min_t is None or ts < min_t:
      min_t = ts
    if max_t is None or ts > max_t:
      max_t = ts
    counts[(bus, addr)] += 1
    lens[(bus, addr)].add(len(data))
    if relay_open_ts_ns is not None and ts >= relay_open_ts_ns:
      post_counts[(bus, addr)] += 1
      post_lens[(bus, addr)].add(len(data))
    if bus in (0, 2, 128):
      by_ts[ts].append((addr, data, bus))

  last_sas_ts: int | None = None
  last_eps_valid_ts: int | None = None
  last_sas_angle = 0.0
  last_eps_angle = 0.0

  for ts in sorted(by_ts):
    ts_frames = by_ts[ts]
    is_post_relay = relay_open_ts_ns is None or ts >= relay_open_ts_ns
    if not is_post_relay:
      continue

    # Track outgoing signer requests on sendcan (0) or panda returned TX bus (128 = 0x80)
    for addr, data, bus in ts_frames:
      if bus in (0, 128) and addr == 0x777 and len(data) >= 1:
        frag = data[0] >> 4
        nibble = data[0] & 0x0F
        if frag == 0xA:
          pending_low_nibble = (nibble, ts)
        elif frag == 0xB and pending_low_nibble is not None:
          low_nib, low_ts = pending_low_nibble
          if 0 <= ts - low_ts <= SIGNER_FRAG_GAP_NS:
            full_seq = (nibble << 4) | low_nib
            signer_req_timestamps[full_seq] = ts
          pending_low_nibble = None

    # Reject truncated/wrong-DLC critical FD frames before parsing so decode implies exact DLC
    rx_frames = [
      (addr, data, bus) for addr, data, bus in ts_frames
      if bus in (0, 2) and (addr not in STRICT_DLC_BY_ADDR or len(data) == STRICT_DLC_BY_ADDR[addr])
    ]
    if not rx_frames:
      continue

    present = {(bus, addr) for addr, _data, bus in rx_frames}
    batch = [(ts, rx_frames)]
    pt_parser.update(batch)
    cam_parser.update(batch)

    if (0, 0x025) in present:
      sas_vals = pt_parser.vl_all["STEER_ANGLE_SENSOR"]["STEER_ANGLE"]
      sas_frac = pt_parser.vl_all["STEER_ANGLE_SENSOR"]["STEER_FRACTION"]
      if sas_vals:
        sas_decoded_frames += len(sas_vals)
        last_sas_angle = float(sas_vals[-1]) + float(sas_frac[-1])
        last_sas_ts = ts

    if (0, 0x127) in present:
      for g in pt_parser.vl_all["GEAR_PACKET_HYBRID"]["GEAR"]:
        gears_hybrid.add(int(g))
    if (0, 0x3BF) in present:
      for g in pt_parser.vl_all["GEAR_PACKET"]["GEAR"]:
        gears_ice.add(int(g))

    if (0, 0x030) in present:
      status_vals = pt_parser.vl_all["EPS_STATUS"]["STEER_ANGLE_STATUS"]
      ang_vals = pt_parser.vl_all["EPS_STATUS"]["STEER_ANGLE"]
      fault_vals = pt_parser.vl_all["EPS_STATUS"]["EPS_FAULT_INHIBIT"]
      cmd_inhibit_vals = pt_parser.vl_all["EPS_STATUS"]["COOPERATIVE_COMMAND_INHIBIT"]
      ang_inhibit_vals = pt_parser.vl_all["EPS_STATUS"]["COOPERATIVE_ANGLE_INHIBIT"]
      eps_decoded_frames += len(status_vals)
      for st, ang, flt, ci, ai in zip(status_vals, ang_vals, fault_vals, cmd_inhibit_vals, ang_inhibit_vals, strict=True):
        if int(st) == 1:
          eps_valid_angle_frames += 1
          last_eps_angle = float(ang)
          last_eps_valid_ts = ts
        else:
          last_eps_valid_ts = None
        if flt or ci or ai:
          eps_inhibit_frames += 1

    if (0, 0x081) in present:
      rl_vals = pt_parser.vl_all["CONTROL_RESULT"]["REQUEST_LOSS"]
      control_result_decoded_frames += len(rl_vals)
      for rl in rl_vals:
        if rl:
          request_loss_frames += 1

    if (2, 0x08A) in present:
      for lat_id in cam_parser.vl_all["CONTROL_REQUEST"]["LATERAL_REQUEST_ID"]:
        if int(lat_id) in (10, 11):
          lta_active_frames += 1
          if (last_sas_ts is not None and last_eps_valid_ts is not None and
              ts - last_sas_ts <= ANGLE_FRESHNESS_NS and ts - last_eps_valid_ts <= ANGLE_FRESHNESS_NS):
            angle_diffs.append(abs(last_eps_angle - last_sas_angle))
          else:
            lta_stale_angle_frames += 1

    if (0, 0x7A9) in present:
      resps = pt_parser.vl_all["SIGNER_RESPONSE"]
      for sid, seq, seq_inv, status in zip(
        resps["SERVICE_ID"], resps["SIGNER_SEQUENCE"], resps["SIGNER_SEQUENCE_INVERTED"], resps["STATUS"], strict=True
      ):
        seq_i = int(seq)
        if int(sid) != SIGNER_SID or int(seq_inv) != (seq_i ^ 0xFF) or int(status) != 0:
          continue
        req_ts = signer_req_timestamps.get(seq_i)
        if req_ts is not None and 0 <= ts - req_ts <= SIGNER_TIMEOUT_NS:
          signer_ok_frames += 1

  duration_s = max(((max_t or 0) - (min_t or 0)) / 1e9, 1e-3)
  key_summary = {}
  for addr, (exp_bus, exp_len, name) in KEY_TSS3_IDS.items():
    obs = []
    for bus in (0, 1, 2, 128):
      if counts[(bus, addr)] > 0:
        obs.append({"bus": bus, "lens": sorted(lens[(bus, addr)]), "hz": round(counts[(bus, addr)] / duration_s, 1)})
    key_summary[f"{hex(addr)} {name}"] = {"expected_bus": exp_bus, "expected_len": exp_len, "observed": obs}

  relay_open_verified = relay_open_ts_ns is not None
  eff_counts = post_counts if relay_open_verified else counts
  eff_lens = post_lens if relay_open_verified else lens

  post_bus0_08a = eff_counts[(0, 0x08A)] > 0
  post_bus2_08a = eff_counts[(2, 0x08A)] > 0
  bus2_has_bsm = eff_counts[(2, 0x3F6)] > 0
  has_hybrid_gear = eff_counts[(0, 0x127)] > 0
  has_ice_gear = eff_counts[(0, 0x3BF)] > 0
  has_valid_gear = bool((gears_hybrid & VALID_HYBRID_GEARS) or (gears_ice & VALID_ICE_GEARS))
  has_0fe = eff_counts[(0, 0x0FE)] > 0
  has_24d = eff_counts[(0, 0x24D)] > 0
  radar_bus1_ids = [hex(a) for a in RADAR_BUS1_ADDRS if counts[(1, a)] > 0]
  max_angle_diff = round(max(angle_diffs), 2) if angle_diffs else None

  checks = {
    "relay_open_verified": relay_open_verified,
    "relay_isolated_08a_on_bus2_only": relay_open_verified and post_bus2_08a and not post_bus0_08a,
    "eps_status_030_32b_on_bus0": 32 in eff_lens[(0, 0x030)] and eps_valid_angle_frames > 0,
    "steer_angle_025_32b_on_bus0": 32 in eff_lens[(0, 0x025)] and sas_decoded_frames > 0,
    "wheel_speeds_0aa_on_bus0": 8 in eff_lens[(0, 0x0AA)],
    "brake_101_on_bus0": 8 in eff_lens[(0, 0x101)],
    "gas_116_on_bus0": 8 in eff_lens[(0, 0x116)],
    "control_result_081_decoded_on_bus0": 32 in eff_lens[(0, 0x081)] and control_result_decoded_frames > 0,
    "decoded_valid_gear_seen": has_valid_gear,
    "bsm_3f6_on_bus2": bus2_has_bsm,
    "radar_bus1_seen": len(radar_bus1_ids) > 0,
    "zero_request_loss": control_result_decoded_frames > 0 and request_loss_frames == 0,
    "zero_eps_inhibit": eps_decoded_frames > 0 and eps_inhibit_frames == 0,
    "stock_lta_seen": lta_active_frames > 0,
    "angle_agreement_ok": max_angle_diff is not None and lta_stale_angle_frames == 0 and max_angle_diff < 15.0,
    "signer_responding": signer_ok_frames > 0,
  }

  return {
    "vin": decode_tacoma_vin(car_vin),
    "eps_architecture": _extract_eps_architecture(car_fw, manifest),
    "duration_s": round(duration_s, 2),
    "relay_open_ts_ns": relay_open_ts_ns,
    "ecu_fw_count": len(car_fw or []),
    "ecu_fw": car_fw or [],
    "manifest": manifest,
    "variant_signals": {
      "hybrid_gear_0x127": has_hybrid_gear,
      "ice_gear_0x3bf": has_ice_gear,
      "gears_hybrid_seen": sorted(gears_hybrid),
      "gears_ice_seen": sorted(gears_ice),
      "cruise_buttons_0x0fe": has_0fe,
      "cruise_buttons_0x24d": has_24d,
      "bsm_0x3f6_bus2": bus2_has_bsm,
      "radar_bus1_ids": radar_bus1_ids,
    },
    "lta_stats": {
      "lta_active_frames": lta_active_frames,
      "eps_decoded_frames": eps_decoded_frames,
      "eps_valid_angle_frames": eps_valid_angle_frames,
      "eps_inhibit_frames": eps_inhibit_frames,
      "sas_decoded_frames": sas_decoded_frames,
      "control_result_decoded_frames": control_result_decoded_frames,
      "request_loss_frames": request_loss_frames,
      "signer_ok_frames": signer_ok_frames,
      "max_eps_sas_angle_diff_deg": max_angle_diff,
    },
    "checks": checks,
    "ready_for_lateral_drive": all(checks[k] for k in (
      "relay_open_verified",
      "relay_isolated_08a_on_bus2_only",
      "eps_status_030_32b_on_bus0",
      "steer_angle_025_32b_on_bus0",
      "wheel_speeds_0aa_on_bus0",
      "brake_101_on_bus0",
      "gas_116_on_bus0",
      "control_result_081_decoded_on_bus0",
      "decoded_valid_gear_seen",
      "zero_request_loss",
      "zero_eps_inhibit",
      "stock_lta_seen",
      "angle_agreement_ok",
      "signer_responding",
    )),
    "key_ids": key_summary,
  }


def load_route_or_log(path_or_route: str) -> tuple[list[tuple[int, int, int, bytes]], str, list[dict], int | None, dict | None]:
  from openpilot.tools.lib.logreader import LogReader

  lr = LogReader(path_or_route)
  frames: list[tuple[int, int, int, bytes]] = []
  car_vin = ""
  car_fw: list[dict] = []
  relay_open_ts_ns: int | None = None
  manifest: dict | None = None

  # Load companion .manifest.json when analyzing a wizard .can.zst capture
  p = Path(path_or_route)
  if p.name.endswith(".can.zst"):
    mpath = p.with_name(p.name.removesuffix(".can.zst") + ".manifest.json")
    if mpath.is_file():
      manifest = json.loads(mpath.read_text(encoding="utf-8"))
      for v in manifest.get("uds", {}).get("vin", {}).values():
        if isinstance(v, dict):
          cand = v.get("vin", "")
          if cand and cand != VIN_UNKNOWN and is_valid_vin(cand):
            car_vin = cand
            break

  for msg in lr:
    which = msg.which()
    if which == "carParams":
      cp = msg.carParams
      if cp.carVin and cp.carVin != VIN_UNKNOWN:
        car_vin = cp.carVin
      car_fw = [
        {
          "ecu": str(fw.ecu),
          "addr": hex(fw.address),
          "subaddr": fw.subAddress,
          "bus": fw.bus,
          "fw_repr": repr(fw.fwVersion),
          "fw_hex": bytes(fw.fwVersion).hex(),
        }
        for fw in cp.carFw
      ]
    elif which == "pandaStates" and relay_open_ts_ns is None:
      for ps in msg.pandaStates:
        if str(ps.safetyModel) == "toyota":
          relay_open_ts_ns = msg.logMonoTime
          break
    elif which == "can":
      for c in msg.can:
        frames.append((msg.logMonoTime, c.src, c.address, bytes(c.dat)))
    elif which == "sendcan":
      for c in msg.sendcan:
        if c.address == 0x777:
          frames.append((msg.logMonoTime, 128, c.address, bytes(c.dat)))

  return frames, car_vin, car_fw, relay_open_ts_ns, manifest


def main() -> None:
  parser = argparse.ArgumentParser(description="Analyze a Tacoma rlog or route for openpilot readiness")
  parser.add_argument("route", help="Route name or path to rlog.zst / .can.zst")
  parser.add_argument("--json-out", type=Path, help="Optional JSON output path")
  args = parser.parse_args()

  frames, car_vin, car_fw, relay_open_ts_ns, manifest = load_route_or_log(args.route)
  report = analyze_can_frames(frames, car_vin=car_vin, car_fw=car_fw, relay_open_ts_ns=relay_open_ts_ns, manifest=manifest)

  if args.json_out:
    args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

  print(json.dumps(report, indent=2))


if __name__ == "__main__":
  main()
