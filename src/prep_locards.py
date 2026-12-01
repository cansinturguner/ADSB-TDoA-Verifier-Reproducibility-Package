#!/usr/bin/env python3
"""Convert one LocaRDS subset into two Parquet tables.

messages.parquet   one row per position report (row_id, aircraft, trusted,
                   t_server, lat, lon, baro_alt, geo_alt, n_all, n_good)
receptions.parquet one row per (report, sensor) reception
                   (row_id, sensor, toa_ns, rssi, good)

Nothing is filtered here except exact duplicate sensors inside one report
(the first value is kept, as in the earlier pipeline). Selection rules are
applied later and recorded in the split manifest.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
import zipfile
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

csv.field_size_limit(sys.maxsize)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fnum(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def truthy(v):
    return str(v).strip().lower() in {"true", "1", "yes"}


def open_member(zf, suffix):
    names = [n for n in zf.namelist() if n.endswith(suffix) and not n.startswith("__MACOSX")]
    if len(names) != 1:
        raise SystemExit(f"expected one member ending in {suffix}, found {names}")
    return names[0], zf.open(names[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True, type=Path)
    ap.add_argument("--subset", required=True, type=int)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--batch", type=int, default=200_000)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    zf = zipfile.ZipFile(a.zip)
    sensor_name, fh = open_member(zf, f"set_{a.subset}_sensors.csv")
    sensors = {}
    with fh:
        for r in csv.DictReader(line.decode("utf-8-sig") for line in fh):
            sensors[int(r["serial"])] = r
    good = {s for s, r in sensors.items() if truthy(r["good"])}
    sensor_rows = {
        "sensor": [], "lat": [], "lon": [], "height": [], "type": [], "good": []
    }
    for s in sorted(sensors):
        r = sensors[s]
        sensor_rows["sensor"].append(s)
        sensor_rows["lat"].append(fnum(r["latitude"]))
        sensor_rows["lon"].append(fnum(r["longitude"]))
        sensor_rows["height"].append(fnum(r["height"]))
        sensor_rows["type"].append(r["type"])
        sensor_rows["good"].append(s in good)
    pq.write_table(pa.table(sensor_rows), a.out / "sensors.parquet")

    aircraft_name, fh = open_member(zf, f"set_{a.subset}_aircraft.csv")
    trusted = set()
    with fh:
        for r in csv.DictReader(line.decode("utf-8-sig") for line in fh):
            if truthy(r["trusted"]):
                trusted.add(int(r["aircraft"]))

    msg_schema = pa.schema([
        ("row_id", pa.int64()), ("aircraft", pa.int32()), ("trusted", pa.bool_()),
        ("t_server", pa.float64()), ("lat", pa.float64()), ("lon", pa.float64()),
        ("baro_alt", pa.float64()), ("geo_alt", pa.float64()),
        ("n_all", pa.int16()), ("n_good", pa.int16()),
    ])
    rec_schema = pa.schema([
        ("row_id", pa.int64()), ("sensor", pa.int32()), ("toa_ns", pa.float64()),
        ("rssi", pa.float32()), ("good", pa.bool_()),
    ])
    mw = pq.ParquetWriter(a.out / "messages.parquet", msg_schema, compression="zstd")
    rw = pq.ParquetWriter(a.out / "receptions.parquet", rec_schema, compression="zstd")

    counts = Counter()
    m = {k: [] for k in msg_schema.names}
    rc = {k: [] for k in rec_schema.names}

    def flush():
        if m["row_id"]:
            mw.write_table(pa.table(m, schema=msg_schema))
            for k in m:
                m[k].clear()
        if rc["row_id"]:
            rw.write_table(pa.table(rc, schema=rec_schema))
            for k in rc:
                rc[k].clear()

    main_name, fh = open_member(zf, f"set_{a.subset}.csv")
    with fh:
        reader = csv.DictReader(line.decode("utf-8") for line in fh)
        for r in reader:
            counts["rows"] += 1
            rid = int(r["id"])
            ac = int(r["aircraft"])
            try:
                meas = json.loads(r["measurements"])
            except (json.JSONDecodeError, TypeError):
                counts["measurement_parse_errors"] += 1
                meas = []
            seen = set()
            n_good = 0
            for item in meas:
                if not isinstance(item, list) or len(item) < 2:
                    counts["bad_measurement_items"] += 1
                    continue
                s = int(item[0])
                if s in seen:
                    counts["duplicate_sensor_in_report"] += 1
                    continue
                seen.add(s)
                toa = fnum(item[1])
                if toa is None:
                    counts["nonfinite_toa"] += 1
                    continue
                g = s in good
                n_good += g
                rc["row_id"].append(rid)
                rc["sensor"].append(s)
                rc["toa_ns"].append(toa)
                rc["rssi"].append(fnum(item[2]) if len(item) > 2 else None)
                rc["good"].append(g)
                counts["receptions"] += 1
            m["row_id"].append(rid)
            m["aircraft"].append(ac)
            m["trusted"].append(ac in trusted)
            m["t_server"].append(fnum(r["timeAtServer"]))
            m["lat"].append(fnum(r["latitude"]))
            m["lon"].append(fnum(r["longitude"]))
            m["baro_alt"].append(fnum(r["baroAltitude"]))
            m["geo_alt"].append(fnum(r["geoAltitude"]))
            m["n_all"].append(len(seen))
            m["n_good"].append(n_good)
            if len(m["row_id"]) >= a.batch:
                flush()
    flush()
    mw.close()
    rw.close()

    report = {
        "subset": a.subset,
        "source_zip": a.zip.name,
        "source_zip_sha256": sha256_file(a.zip),
        "members": [sensor_name, aircraft_name, main_name],
        "sensors_total": len(sensors),
        "sensors_good": len(good),
        "aircraft_trusted": len(trusted),
        "counts": dict(counts),
        "outputs": {
            n: sha256_file(a.out / n)
            for n in ("sensors.parquet", "messages.parquet", "receptions.parquet")
        },
    }
    (a.out / "prep_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
