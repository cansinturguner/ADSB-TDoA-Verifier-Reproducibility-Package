"""Receiver sets per position report.

A ReceiverSets object holds, for every selected report, the claimed position
and the list of GPS-synchronised receivers that heard it, in a flat (CSR)
layout: rows of report m live in [ptr[m], ptr[m+1]).
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

C = 299_792_458.0  # m/s
C_M_PER_NS = C * 1e-9
WGS84_A = 6378137.0
WGS84_E2 = 6.69437999014e-3


def geodetic_to_ecef(lat_deg, lon_deg, h_m):
    lat = np.radians(np.asarray(lat_deg, dtype=np.float64))
    lon = np.radians(np.asarray(lon_deg, dtype=np.float64))
    h = np.asarray(h_m, dtype=np.float64)
    s, c = np.sin(lat), np.cos(lat)
    n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * s * s)
    return np.stack([(n + h) * c * np.cos(lon), (n + h) * c * np.sin(lon),
                     (n * (1.0 - WGS84_E2) + h) * s], axis=-1)


def up_vector(xyz):
    """Approximate local vertical (geodetic normal) at ECEF points."""
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1.0 - WGS84_E2))
    lon = np.arctan2(y, x)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


@dataclass
class ReceiverSets:
    subset: int
    row_id: np.ndarray      # (M,) int64
    aircraft: np.ndarray    # (M,) int32
    trusted: np.ndarray     # (M,) bool
    t_server: np.ndarray    # (M,) float64 seconds
    claim: np.ndarray       # (M,3) claimed ECEF, metres
    alt_m: np.ndarray       # (M,) claimed altitude used, metres
    ptr: np.ndarray         # (M+1,) int64
    sensor: np.ndarray      # (N,) int32
    toa_ns: np.ndarray      # (N,) float64
    rssi: np.ndarray        # (N,) float32
    sensor_xyz: dict        # sensor id -> (3,) ECEF

    @property
    def n_rx(self):
        return np.diff(self.ptr)

    def __len__(self):
        return len(self.row_id)

    def take(self, idx):
        idx = np.asarray(idx)
        starts, stops = self.ptr[idx], self.ptr[idx + 1]
        counts = stops - starts
        flat = np.repeat(starts - np.concatenate([[0], np.cumsum(counts)[:-1]]), counts) + np.arange(counts.sum())
        return ReceiverSets(
            self.subset, self.row_id[idx], self.aircraft[idx], self.trusted[idx], self.t_server[idx],
            self.claim[idx], self.alt_m[idx], np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
            self.sensor[flat], self.toa_ns[flat], self.rssi[flat], self.sensor_xyz)

    def sensor_positions(self):
        ids = np.array(sorted(self.sensor_xyz))
        table = np.stack([self.sensor_xyz[i] for i in ids])
        pos = np.searchsorted(ids, self.sensor)
        return table[pos]

    def save(self, path):
        ids = np.array(sorted(self.sensor_xyz))
        np.savez(path, subset=self.subset, row_id=self.row_id, aircraft=self.aircraft, trusted=self.trusted,
                 t_server=self.t_server, claim=self.claim, alt_m=self.alt_m, ptr=self.ptr, sensor=self.sensor,
                 toa_ns=self.toa_ns, rssi=self.rssi, sensor_ids=ids,
                 sensor_table=np.stack([self.sensor_xyz[i] for i in ids]))

    @staticmethod
    def load(path):
        z = np.load(path)
        sx = {int(i): z["sensor_table"][k] for k, i in enumerate(z["sensor_ids"])}
        return ReceiverSets(int(z["subset"]), z["row_id"], z["aircraft"], z["trusted"], z["t_server"],
                            z["claim"], z["alt_m"], z["ptr"], z["sensor"], z["toa_ns"], z["rssi"], sx)


def build_sets(processed_dir: Path, subset: int, min_rx: int = 2, trusted_only: bool = False):
    """Join reports with their GPS-synchronised receptions.

    Altitude: geometric altitude when present, else barometric (as in the
    earlier pipeline). Reports without a finite position are dropped.
    """
    d = Path(processed_dir)
    sens = pd.read_parquet(d / "sensors.parquet")
    sens = sens[sens.good & sens.lat.notna() & sens.lon.notna() & sens.height.notna()]
    sensor_xyz = {int(s): xyz for s, xyz in zip(sens.sensor, geodetic_to_ecef(sens.lat, sens.lon, sens.height))}

    m = pd.read_parquet(d / "messages.parquet")
    m = m[m.n_good >= min_rx]
    if trusted_only:
        m = m[m.trusted]
    alt = m.geo_alt.where(m.geo_alt.notna(), m.baro_alt)
    ok = m.lat.notna() & m.lon.notna() & alt.notna() & m.t_server.notna()
    m = m[ok].assign(alt_m=alt[ok]).sort_values("row_id")

    r = pq.read_table(d / "receptions.parquet", filters=[("good", "=", True)],
                      columns=["row_id", "sensor", "toa_ns", "rssi"]).to_pandas()
    r = r[r.row_id.isin(m.row_id.values) & r.sensor.isin(list(sensor_xyz))]
    r = r.sort_values(["row_id", "sensor"], kind="stable")
    counts = r.groupby("row_id", sort=True).size()
    m = m[m.row_id.isin(counts.index)]
    counts = counts.reindex(m.row_id.values)
    keep = (counts >= min_rx).values
    m = m[keep]
    r = r[r.row_id.isin(m.row_id.values)]
    counts = r.groupby("row_id", sort=True).size().reindex(m.row_id.values).values
    ptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)

    return ReceiverSets(
        subset=subset,
        row_id=m.row_id.values.astype(np.int64),
        aircraft=m.aircraft.values.astype(np.int32),
        trusted=m.trusted.values.astype(bool),
        t_server=m.t_server.values.astype(np.float64),
        claim=geodetic_to_ecef(m.lat.values, m.lon.values, m.alt_m.values),
        alt_m=m.alt_m.values.astype(np.float64),
        ptr=ptr,
        sensor=r.sensor.values.astype(np.int32),
        toa_ns=r.toa_ns.values.astype(np.float64),
        rssi=r.rssi.values.astype(np.float32),
        sensor_xyz=sensor_xyz,
    )
