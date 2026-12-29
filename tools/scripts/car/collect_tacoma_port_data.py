#!/usr/bin/env python3
"""Collect Tacoma TSS 3.0 UDS firmware, DTCs, per-bus CAN census, and guided bookmarks."""
import argparse
import json
import select
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import zstandard as zstd

import openpilot.cereal.messaging as messaging
from opendbc.car.ecu_addrs import get_all_ecu_addrs
from opendbc.car.fw_query_definitions import StdQueries
from opendbc.car.isotp_parallel_query import IsoTpParallelQuery
from opendbc.car.uds import FUNCTIONAL_ADDRS, get_dtc_num_as_str, get_dtc_status_names
from opendbc.car.vin import VIN_UNKNOWN, get_vin, is_valid_vin
from openpilot.common.params import Params
from openpilot.selfdrive.car.card import can_comm_callbacks
from tools.scripts.car.analyze_tacoma_route import classify_eps_f181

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


class BoundedObdMux:
  """Set ELM327 OBD mux state and verify via pandaStates.safetyParam (0=muxed, 1=unmuxed)."""

  def __init__(self, params: Params, initial_enabled: bool, timeout_s: float = 3.0):
    self.params = params
    self.timeout_s = timeout_s
    self.current = initial_enabled
    self.ps_sock = messaging.sub_sock("pandaStates", timeout=100)

  def set(self, enabled: bool) -> bool:
    if self.current == enabled:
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
  if rx_addr < 0x800 and rx_addr - 8 not in FUNCTIONAL_ADDRS:
    return rx_addr - 8
  # Standard ISO-TP 29-bit physical response: 0x18DAF1xx -> request 0x18DAxxF1
  if (rx_addr & 0xFFFF0000) == 0x18DA0000 and ((rx_addr >> 8) & 0xFF) == 0xF1:
    ecu_id = rx_addr & 0xFF
    return 0x18DA00F1 | (ecu_id << 8)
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
            [StdQueries.TESTER_PRESENT_RESPONSE, StdQueries.DEFAULT_DIAGNOSTIC_RESPONSE, StdQueries.EXTENDED_DIAGNOSTIC_RESPONSE, resp],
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
  parser.add_argument("--uds", action="store_true", help="Run active 11-bit + 29-bit UDS sweep (requires card stopped, pandad running)")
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
    if card_is_running() and not args.force_uds:
      raise SystemExit("Refusing --uds while selfdrive.car.card is running (would conflict on sendcan). Stop card and keep ignition on + pandad running.")
    print("Waiting for pandad ELM327 mode...")
    params = Params()
    ok, model, initial_mux = wait_for_elm327(params)
    if not ok:
      raise SystemExit(
        f"pandad is in safetyModel={model!r}, expected 'elm327'. " +
        "Run manager with BLOCK=card and ignition on so hardwared publishes deviceState.started=True."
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
