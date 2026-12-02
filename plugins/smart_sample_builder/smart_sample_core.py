#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John Edward Stranzl, Jr.
# Affiliation(s): University of Nebraska-Lincoln
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

# smart_sample_core.py
#
# Smart Sample Builder: the pipeline, with no Qt, so the same code can run from the plugin,
# a command line or an agent.
#
#   find(location)            1-2  Location, Discover: cameras and sensor series near it
#   check_coverage(selected)  3-5  list images and fetch readings, coverage, suggestions
#   build(selected, choices)  3-8  download, quality check, align, package the sample
#
# Image coverage for the suggestions comes from the image lists, before the images are
# downloaded and quality checked. The fitness report then shows coverage after the quality
# check for the chosen window, and says so when the window no longer meets the threshold.

import uuid
from datetime import datetime, time, timedelta, timezone
from pathlib import Path

import pandas as pd

import smart_sample_alignment as alignment
import smart_sample_coverage as coverage
import smart_sample_report as fitness_report
import smart_sample_manifests as manifests
import smart_sample_quality as quality
from smart_sample_common import (KIND_CAMERA, KIND_SENSOR, GROUND_TRUTH, RequestLog, iso_utc, local_day,
                           local_midnight_utc, safe_name,
                           seconds_text, sha256_file, site_zone, utc_text, write_json)
from smart_sample_usgs import (HivisCameras, UsgsSensors, PERIOD_DAILY, PERIOD_INSTANTANEOUS, SOURCE_HIVIS,
                          SOURCE_USGS_SENSORS, resolve_location)

PLUGIN_NAME = "Smart Sample Builder"
PLUGIN_VERSION = "0.1.0"

FORMAT_CROISSANT = "Croissant"
FORMAT_RO_CRATE = "RO-Crate"
FORMAT_BOTH = "Croissant and RO-Crate"
FORMATS = [FORMAT_BOTH, FORMAT_CROISSANT, FORMAT_RO_CRATE]

SOURCES = [
    {"name": "USGS NIMS API (HIVIS camera list)", "url": "https://api.waterdata.usgs.gov/nims/v0", "api": True,
     "description": "Camera locations, time zones and image folders."},
    {"name": "USGS HIVIS image bucket", "url": "https://usgs-nims-images.s3.amazonaws.com/", "api": True,
     "description": "Camera images."},
    {"name": "USGS Water Data APIs", "url": "https://api.waterdata.usgs.gov/ogcapi/v0", "api": True,
     "description": "Sensor series and readings."},
    {"name": "USGS NLDI", "url": "https://api.water.usgs.gov/nldi/linked-data", "api": True,
     "description": "Stream gages up and down the river from the location."},
    {"name": "Geoconnex (Open Knowledge Network)", "url": "https://apps.okn.us/geoconnex/sparql", "api": True,
     "description": "Persistent site identifiers."},
]


def host_version():
    """(application name, version) of the GRIME AI install this runs in, as far as it can be found."""
    try:
        from appcore import app_identity
        name = getattr(app_identity, "APP_NAME", None) or "GRIME AI"
        for attr in ("SW_VERSION", "APP_VERSION", "VERSION", "__version__"):
            v = getattr(app_identity, attr, None)
            if v:
                return name, str(v)
    except Exception:
        name = "GRIME AI"
    try:
        import appcore
        v = getattr(appcore, "__version__", None)
        if v:
            return name, str(v)
    except Exception:
        pass
    return name, "unknown"


class Cancelled(Exception):
    pass


class SmartSampleBuilder:

    def __init__(self, settings, usgs_key="", status=print, progress=lambda done, total: None,
                 cancelled=lambda: False):
        self.s = dict(settings)
        self.key = usgs_key
        self.status = status
        self.progress = progress
        self.cancelled = cancelled
        self.log = RequestLog()
        self.cameras = HivisCameras(self.s, usgs_key, self.log, status)
        self.sensors = UsgsSensors(self.s, usgs_key, self.log, status)
        self.location = None            # (label, lat, lon)
        self.found = []                 # [Candidate]
        self.images = {}                # camera key -> [image dicts] over the analysis period
        self.readings = {}              # series key -> DataFrame over the analysis period
        self.analysis = None            # coverage.CoverageResult
        self.zone_name = "UTC"
        self.zone = timezone.utc
        self.started = datetime.now(timezone.utc)

    def _check(self):
        if self.cancelled():
            raise Cancelled()

    # ==================================================================================================================
    # 1-2. Location and discovery
    # ==================================================================================================================
    def find(self, location_text):
        self.location = resolve_location(location_text, self.cameras, self.s, self.key, self.log)
        label, lat, lon = self.location
        self.status(f"Location: {label} ({lat:.6f}, {lon:.6f})")
        cams = self.cameras.find(lat, lon)
        self._check()
        self.status(f"{len(cams)} camera(s) within {float(self.s['radius_km']):g} km.")
        series = self.sensors.find(lat, lon)
        self.status(f"{len(series)} readable sensor series found"
                    + (f"; {len(self.sensors.not_readable)} other series are not readable as values"
                       if self.sensors.not_readable else "") + ".")
        self.found = cams + series
        return self.found

    # ==================================================================================================================
    # 3-5. Coverage and suggestions
    # ==================================================================================================================
    def _analysis_period(self, selected, user_range):
        cams = [c for c in selected if c.kind == KIND_CAMERA]
        if not cams:
            raise ValueError("Select at least one camera; a Smart Sample is built around its images.")
        self.zone_name = cams[0].details.get("tz") or "UTC"
        self.zone = site_zone(self.zone_name)
        if user_range:
            first_day, last_day = user_range
        else:
            firsts = [c.first_utc for c in cams if c.first_utc]
            lasts = [c.last_utc for c in cams if c.last_utc]
            if not firsts or not lasts:
                raise ValueError("The cameras' image dates are unknown; enter a time range.")
            first_day, last_day = local_day(min(firsts), self.zone), local_day(max(lasts), self.zone)
        start_utc = local_midnight_utc(first_day, self.zone)
        end_utc = local_midnight_utc(last_day + timedelta(days=1), self.zone)
        return first_day, last_day, start_utc, end_utc

    def image_window(self):
        if self.s["image_all_day"]:
            return None
        return (time.fromisoformat(self.s["image_start_time"]), time.fromisoformat(self.s["image_end_time"]))

    def check_coverage(self, selected, user_range=None):
        first_day, last_day, start_utc, end_utc = self._analysis_period(selected, user_range)
        self.status(f"Analysis period {first_day} to {last_day} ({self.zone_name}).")
        streams = []
        steps = len(selected)
        for i, cand in enumerate(selected, start=1):
            self._check()
            if cand.kind == KIND_CAMERA:
                imgs = self.cameras.list_images(cand, start_utc, end_utc, self.cancelled)
                self.images[cand.key] = imgs
                streams.append(coverage.Stream(cand.key, f"{cand.id} images", coverage.STREAM_IMAGES,
                                               times=[x["time_utc"] for x in imgs]))
                self.status(f"{cand.id}: {len(imgs):,} images in the analysis period.")
            else:
                df = self.sensors.readings(cand, start_utc, end_utc, self.cancelled)
                self.readings[cand.key] = df
                period = cand.details.get("computation_period_identifier")
                label = f"{cand.site_id} {cand.label}"
                if period == PERIOD_DAILY:
                    streams.append(coverage.Stream(cand.key, label, coverage.STREAM_DAILY,
                                                   dates={d for d, v in zip(df["date"], df["value"]) if pd.notna(v)}))
                else:
                    streams.append(coverage.Stream(cand.key, label, coverage.STREAM_INSTANTANEOUS,
                                                   times=list(df.dropna(subset=["value"])["time_utc"].dt.to_pydatetime()),
                                                   usgs_gap_s=self.sensors.gap_seconds(cand)))
                self.status(f"{label}: {len(df):,} readings in the analysis period.")
            self.progress(i, steps)
        self._check()
        self.analysis = coverage.analyze(streams, first_day, last_day, self.zone, self.zone_name, self.s,
                                         self.image_window())
        return self.analysis

    def images_in_window(self, cand, window):
        first_day, last_day = window
        win = self.image_window()
        out = []
        for img in self.images.get(cand.key, []):
            t_local = img["time_utc"].astimezone(self.zone)
            if first_day <= t_local.date() <= last_day and coverage.in_daily_window(t_local, win):
                out.append(img)
        return out

    def estimate(self, selected, window):
        """(images, bytes) the sample would download for this window."""
        n, size = 0, 0
        for c in selected:
            if c.kind == KIND_CAMERA:
                imgs = self.images_in_window(c, window)
                n += len(imgs)
                size += sum(i["size"] for i in imgs)
        return n, size

    # ==================================================================================================================
    # 3-8. Build
    # ==================================================================================================================
    def build(self, selected, choices, output_parent):
        """
        choices:
            window       (first date, last date), local dates
            decisions    [{id, item, suggested_text, reason, decision, used_text, why}]
            tolerances   {series key: seconds}
            method       alignment method
            window_s     window width for Window average, seconds
            run_quality  bool
            format       one of FORMATS
        Returns the sample folder.
        """
        window = choices["window"]
        first_day, last_day = window
        cams = [c for c in selected if c.kind == KIND_CAMERA]
        series = [c for c in selected if c.kind == KIND_SENSOR]
        label = self.location[0]
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        folder = Path(output_parent) / f"SmartSample_{safe_name(cams[0].id)}_{first_day:%Y%m%d}_{last_day:%Y%m%d}_{stamp}"
        folder.mkdir(parents=True, exist_ok=True)
        sample_id = str(uuid.uuid4())

        # ---- images ------------------------------------------------------------------------------------------------
        image_rows = []
        to_get = [(c, img) for c in cams for img in self.images_in_window(c, window)]
        for i, (c, img) in enumerate(to_get, start=1):
            self._check()
            if i % 25 == 1:
                self.status(f"Downloading image {i:,} of {len(to_get):,}…")
            path, digest = self.cameras.download(img, folder / "images" / safe_name(c.id))
            image_rows.append({"Camera ID": c.id, "Image File": img["name"],
                               "Image Path": f"images/{safe_name(c.id)}/{img['name']}",
                               "Image Time (UTC)": utc_text(img["time_utc"]),
                               "Image Time (Local)": img["time_utc"].astimezone(self.zone).strftime("%Y-%m-%d %H:%M:%S"),
                               "Local Date": img["time_utc"].astimezone(self.zone).date().isoformat(),
                               "_t": img["time_utc"], "_cam": c.key,
                               "Size (bytes)": path.stat().st_size, "SHA-256": digest, "S3 ETag": img["etag"],
                               "Source URL": img["url"]})
            self.progress(i, len(to_get))
        images = pd.DataFrame(image_rows)
        for c in cams:
            sub = images[images["_cam"] == c.key] if not images.empty else images
            cam_dir = folder / "images" / safe_name(c.id)
            cam_dir.mkdir(parents=True, exist_ok=True)
            sub[["Image File", "Image Time (UTC)", "Size (bytes)", "SHA-256", "S3 ETag", "Source URL"]
                ].to_csv(cam_dir / "Image_Checksums.csv", index=False) if not sub.empty else \
                pd.DataFrame(columns=["Image File"]).to_csv(cam_dir / "Image_Checksums.csv", index=False)

        # ---- quality check (a derived layer) ----------------------------------------------------------------------
        qc_rows, qc_summaries, after_qc = [], {}, {}
        images["QC Pass"], images["QC Result"] = True, "Not checked"
        if choices["run_quality"] and not images.empty:
            qdir = folder / "derived" / "quality_flags"
            qdir.mkdir(parents=True, exist_ok=True)
            for c in cams:
                self._check()
                sub = images[images["_cam"] == c.key]
                if sub.empty:
                    continue
                self.status(f"{c.id}: quality check of {len(sub):,} images…")
                paths = [folder / p for p in sub["Image Path"]]
                df, summary = quality.check_camera(paths, self.s["quality_check"], self.status, self.cancelled)
                df.to_csv(qdir / f"{safe_name(c.id)}_Quality_Flags.csv", index=False)
                qc_summaries[c.id] = summary
                result = dict(zip(df["Image File"], zip(df["QC Pass"], df["QC Result"])))
                mask = images["_cam"] == c.key
                images.loc[mask, "QC Pass"] = images.loc[mask, "Image File"].map(lambda n: result.get(n, (False, ""))[0])
                images.loc[mask, "QC Result"] = images.loc[mask, "Image File"].map(lambda n: result.get(n, (False, ""))[1])
                qc_rows.append({"Camera": c.id, "Images Checked": summary["images_checked"],
                                "Images Passed": summary["images_passed"],
                                "How FFT Blur Was Decided": summary["fft_blur_mode"] or ""})
                passed = [t for t, ok in zip(images.loc[mask, "_t"], images.loc[mask, "QC Pass"]) if ok]
                st = coverage.Stream(c.key, f"{c.id} images", coverage.STREAM_IMAGES, times=passed)
                after_qc[c.key] = coverage.analyze([st], first_day, last_day, self.zone, self.zone_name, self.s,
                                                   self.image_window()).streams[0]
            write_json(qdir / "Quality_Check_Settings.json", qc_summaries)

        # ---- sensors, ground truth, alignment ----------------------------------------------------------------------
        method = choices["method"]
        start_utc = local_midnight_utc(first_day, self.zone)
        end_utc = local_midnight_utc(last_day + timedelta(days=1), self.zone)
        aligned = images[["Camera ID", "Image File", "Image Path", "Image Time (UTC)", "Image Time (Local)",
                          "Local Date", "QC Pass", "QC Result"]].copy() if not images.empty else pd.DataFrame()
        key_rows, series_summary, column_specs = [], [], []
        (folder / "sensors").mkdir(exist_ok=True)
        gt_dir = folder / "ground_truth" / "sensors"
        for c in series:
            self._check()
            df = self.readings.get(c.key, pd.DataFrame())
            period = c.details.get("computation_period_identifier")
            is_daily = period == PERIOD_DAILY
            code = c.details.get("parameter_code", "")
            unit = c.details.get("unit_of_measure", "")
            tag = f"{c.site_id} {c.details.get('parameter_name') or code} ({unit}) " \
                  f"{'Daily' if is_daily else 'Instantaneous'}"
            if is_daily:
                df = df[(df["date"] >= first_day) & (df["date"] <= last_day)].copy()
            else:
                df = df[(df["time_utc"] >= start_utc) & (df["time_utc"] < end_utc)].copy()
            labels = [alignment.label_ground_truth(c.details, a, alignment.METHOD_NEAREST, self.s, is_daily)
                      for a in df["approval_status"]]
            df["value_type"] = [x[0] for x in labels]
            df["value_type_reason"] = [x[1] for x in labels]
            out = pd.DataFrame({
                ("Date (Site Local)" if is_daily else "Time (UTC)"):
                    (df["date"].astype(str) if is_daily else df["time_utc"].dt.strftime("%Y-%m-%d %H:%M:%S")),
                "Value": df["value"], "Unit": df["unit"], "Approval Status": df["approval_status"],
                "Qualifier": df["qualifier"], "Last Modified": df["last_modified"],
                "Value Type": df["value_type"], "Value Type Reason": df["value_type_reason"]})
            fname = f"{safe_name(c.site_id)}_{code}_{'Daily' if is_daily else 'Instantaneous'}_{c.id}.csv"
            out.to_csv(folder / "sensors" / fname, index=False)
            gt = out[out["Value Type"] == GROUND_TRUTH]
            if not gt.empty:
                gt_dir.mkdir(parents=True, exist_ok=True)
                gt.to_csv(gt_dir / fname, index=False)

            tol = choices["tolerances"].get(c.key)
            gt_aligned, n_aligned = 0, 0
            if not aligned.empty:
                if is_daily:
                    res = alignment.align_daily([pd.Timestamp(d).date() for d in aligned["Local Date"]], df)
                    aligned[f"{tag}: Value"] = res["value"].values
                    aligned[f"{tag}: Reading Date"] = res["reading_date"].values
                else:
                    res = alignment.align_instantaneous(images["_t"].map(pd.Timestamp), df, method, tol,
                                                        choices["window_s"])
                    aligned[f"{tag}: Value"] = res["value"].values
                    aligned[f"{tag}: Reading Time (UTC)"] = res["reading_time_utc"].dt.strftime("%Y-%m-%d %H:%M:%S").values
                    aligned[f"{tag}: Time Offset (s)"] = res["offset_s"].values
                    aligned[f"{tag}: Readings Used"] = res["readings_used"].values
                aligned[f"{tag}: Approval Status"] = res["approval_status"].values
                aligned[f"{tag}: Qualifier"] = res["qualifier"].values
                vt = [alignment.label_ground_truth(c.details, a, method, self.s, is_daily) if f == "" else ("", "")
                      for a, f in zip(res["approval_status"], res["flag"])]
                aligned[f"{tag}: Value Type"] = [x[0] for x in vt]
                aligned[f"{tag}: Value Type Reason"] = [x[1] for x in vt]
                aligned[f"{tag}: Flag"] = res["flag"].values
                n_aligned = int((res["flag"] == "").sum())
                gt_aligned = sum(1 for x in vt if x[0] == GROUND_TRUTH)

            approved = int(df["approval_status"].isin(self.s["ground_truth_approval_values"]).sum())
            series_summary.append({
                "Series": tag, "Site": c.site_id,
                "Distance (km)": f"{c.distance_km:.3f}" if c.distance_km is not None else "",
                "Readings": len(df), "Approved": approved, "Provisional or other": len(df) - approved,
                "Aligned Values": n_aligned, "Ground Truth Values": gt_aligned, "ground_truth_values": gt_aligned,
                "Tolerance": "Same local date" if is_daily else (seconds_text(tol) if tol is not None else "None"),
                "Method": "Daily value for the image's date" if is_daily else method,
            })
            key_rows.append({
                "Column Prefix": tag, "Site ID": c.site_id, "Geoconnex Site URI": c.geoconnex_uri,
                "Parameter Code": code, "Parameter": c.details.get("parameter_name", ""), "Unit": unit,
                "Statistic": c.details.get("computation_identifier", ""),
                "Record Type": "Daily" if is_daily else "Instantaneous", "Time Series ID": c.id,
                "Distance (km)": round(c.distance_km, 3) if c.distance_km is not None else None,
                "How Found": c.how_found,
                "Alignment": "Daily value for the image's local date" if is_daily else method,
                "Tolerance (s)": None if is_daily else tol,
                "Window Width (s)": choices["window_s"] if (method == alignment.METHOD_WINDOW and not is_daily) else None,
                "Readings File": f"sensors/{fname}",
            })
            column_specs += self._series_columns(tag, is_daily)

        (folder / "aligned").mkdir(exist_ok=True)
        aligned.to_csv(folder / "aligned" / "Image_Sensor_Table.csv", index=False)
        pd.DataFrame(key_rows).to_csv(folder / "aligned" / "Series_Key.csv", index=False)

        # ---- provenance, raw, report, readme, manifests -------------------------------------------------------------
        created = datetime.now(timezone.utc)
        host, host_ver = host_version()
        raw_dir = folder / "raw"
        raw_dir.mkdir(exist_ok=True)
        for name, data in self.log.raw.items():
            (raw_dir / name).write_bytes(data)

        decisions = choices["decisions"]
        limits = self._limits(cams, series, images, after_qc, window, series_summary, choices)
        provenance = {
            "sample_id": sample_id,
            "built_by": f"{PLUGIN_NAME} {PLUGIN_VERSION}",
            "host": f"{host} {host_ver}",
            "build_started_utc": utc_text(self.started),
            "build_finished_utc": utc_text(created),
            "location": {"text": label, "latitude": self.location[1], "longitude": self.location[2]},
            "reach_nhdplus_comid": self.sensors.reach_comid,
            "time_window_local": [first_day.isoformat(), last_day.isoformat()],
            "time_zone": self.zone_name,
            "image_daily_window_local": None if self.s["image_all_day"] else
                [self.s["image_start_time"], self.s["image_end_time"]],
            "settings": {k: v for k, v in self.s.items() if k not in ("location_history",)},
            "selected": [self._cand_record(c) for c in selected],
            "found_not_selected": [self._cand_record(c) for c in self.found if c.key not in {x.key for x in selected}],
            "series_not_readable_as_values": [self._cand_record(c) for c in self.sensors.not_readable],
            "geoconnex_error": self.sensors.geoconnex_error,
            "suggestions_and_choices": decisions,
            "alignment_method": method,
            "quality_check": qc_summaries,
            "ground_truth_rules": {
                "approval_values": self.s["ground_truth_approval_values"],
                "computed_parameter_codes": self.s["computed_parameter_codes"],
                "rule": "Ground truth = one approved instantaneous reading of a measured parameter, taken as it "
                        "was measured (Nearest reading). Everything else is derived.",
            },
            "limits": limits,
            "requests": self.log.entries,
        }
        write_json(folder / "Provenance.json", provenance)

        cov = self.analysis
        win_cov = [d for d in cov.days if first_day <= d <= last_day]
        coverage_rows = [{"Stream": c.stream.label,
                          "Interval": seconds_text(c.interval_s) if c.interval_s else
                                      ("1 day" if c.stream.kind == coverage.STREAM_DAILY else ""),
                          "Days Meeting Threshold": f"{c.days_met(win_cov, cov.threshold)} of {len(win_cov)}",
                          "First": utc_text(c.first) if hasattr(c.first, "hour") else (c.first or ""),
                          "Last": utc_text(c.last) if hasattr(c.last, "hour") else (c.last or "")}
                         for c in cov.streams]
        for c in after_qc.values():
            coverage_rows.append({"Stream": f"{c.stream.label} (after quality check)",
                                  "Interval": seconds_text(c.interval_s) if c.interval_s else "",
                                  "Days Meeting Threshold": f"{c.days_met(win_cov, cov.threshold)} of {len(win_cov)}",
                                  "First": utc_text(c.first), "Last": utc_text(c.last)})
        gaps = [g for g in coverage.gap_rows(cov) if first_day.isoformat() <= g["Gap End"][:10]
                and g["Gap Start"][:10] <= last_day.isoformat()]
        fmt = choices["format"]
        formats = []
        if fmt in (FORMAT_BOTH, FORMAT_CROISSANT):
            formats.append("croissant.json")
        if fmt in (FORMAT_BOTH, FORMAT_RO_CRATE):
            formats.append("ro-crate-metadata.json")
        name = f"Smart Sample: {label}, {first_day} to {last_day}"
        n_images = len(images)
        ctx = {
            "name": name, "sample_id": sample_id, "created_utc": utc_text(created),
            "software": f"{PLUGIN_NAME} {PLUGIN_VERSION} ({host} {host_ver})",
            "summary_rows": [
                {"Item": "Location", "Value": f"{label} ({self.location[1]:.6f}, {self.location[2]:.6f})"},
                {"Item": "Time window (local)", "Value": f"{first_day} to {last_day} ({self.zone_name})"},
                {"Item": "Daily image window (local)", "Value": "All day" if self.s["image_all_day"] else
                    f"{self.s['image_start_time']} to {self.s['image_end_time']}"},
                {"Item": "Cameras", "Value": ", ".join(c.id for c in cams)},
                {"Item": "Images", "Value": f"{n_images:,}" + (f" ({int(images['QC Pass'].sum()):,} passed the quality check)"
                                                               if choices["run_quality"] and n_images else "")},
                {"Item": "Sensor series", "Value": len(series)},
                {"Item": "Alignment", "Value": method},
            ],
            "limits": limits, "decisions": decisions,
            "threshold_percent": float(self.s["coverage_threshold_percent"]), "zone_name": self.zone_name,
            "coverage_svg": fitness_report.coverage_svg(cov, window, after_qc),
            "coverage_rows": coverage_rows, "gap_rows": gaps, "series_summary": series_summary,
            "qc_rows": qc_rows, "formats": formats, "license_text": self.s["license_text"],
        }
        fitness_report.write_report(folder / "Fitness_Report.html", ctx)
        fitness_report.write_readme(folder / "README.txt", ctx)

        desc = self._description(folder, name, sample_id, created, window, cams, series, images, column_specs,
                                 host, host_ver)
        if "croissant.json" in formats:
            write_json(folder / "croissant.json", manifests.croissant(desc))
        if "ro-crate-metadata.json" in formats:
            desc = self._description(folder, name, sample_id, created, window, cams, series, images, column_specs,
                                     host, host_ver)      # again, so it lists croissant.json too
            write_json(folder / "ro-crate-metadata.json", manifests.ro_crate(desc))
        self.status(f"Wrote {folder}")
        return folder

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _series_columns(tag, is_daily):
        cols = [(f"{tag}: Value", "float", None, "The matched value (missing when none is within tolerance)."),
                (f"{tag}: Approval Status", "text", None, "The source's approval status of the reading(s) used."),
                (f"{tag}: Qualifier", "text", None, "The source's qualifiers on the reading(s) used."),
                (f"{tag}: Value Type", "text", None,
                 "'Ground truth' or 'Derived' for this value; Value Type Reason says why."),
                (f"{tag}: Value Type Reason", "text", None, "Why the value is ground truth or derived."),
                (f"{tag}: Flag", "text", None, "Why the value is missing, or blank.")]
        if is_daily:
            cols.insert(1, (f"{tag}: Reading Date", "text", None, "The local date of the daily value used."))
        else:
            cols.insert(1, (f"{tag}: Reading Time (UTC)", "text", None, "Time of the reading used (Nearest reading)."))
            cols.insert(2, (f"{tag}: Time Offset (s)", "float", None,
                            "Reading time minus image time; for Interpolation, the farther of the two readings; blank "
                            "for Window average."))
            cols.insert(3, (f"{tag}: Readings Used", "int", None, "How many readings the value comes from."))
        return [{"name": n, "type": t, "role": r, "description": d} for n, t, r, d in cols]

    def _cand_record(self, c):
        return {"kind": c.kind, "source": c.source, "id": c.id, "label": c.label, "site_id": c.site_id,
                "latitude": c.lat, "longitude": c.lon,
                "distance_km": round(c.distance_km, 3) if c.distance_km is not None else None,
                "first_utc": utc_text(c.first_utc), "last_utc": utc_text(c.last_utc),
                "geoconnex_uri": c.geoconnex_uri, "how_found": c.how_found}

    def _limits(self, cams, series, images, after_qc, window, series_summary, choices):
        first_day, last_day = window
        cov = self.analysis
        out = []
        days = [d for d in cov.days if first_day <= d <= last_day]
        used = {c.key for c in cams + series}
        for c in cov.streams:
            if c.stream.key not in used:
                continue
            met = c.days_met(days, cov.threshold)
            if met < len(days):
                out.append(f"{c.stream.label} is below {cov.threshold * 100:g}% coverage on {len(days) - met} of "
                           f"{len(days)} days in the window.")
        for c in after_qc.values():
            met = c.days_met(days, cov.threshold)
            if met < len(days):
                out.append(f"After the quality check, {c.stream.label} is below {cov.threshold * 100:g}% coverage on "
                           f"{len(days) - met} of {len(days)} days in the window.")
        computed = set(self.s["computed_parameter_codes"])
        for c, s in zip(series, series_summary):
            is_daily = c.details.get("computation_period_identifier") == PERIOD_DAILY
            if is_daily:
                out.append(f"{s['Series']}: daily values are computed by the agency, so they are derived.")
            elif c.details.get("parameter_code") in computed:
                out.append(f"{s['Series']}: the agency computes this parameter from other measurements, so its "
                           f"values are derived.")
            elif s["Provisional or other"]:
                out.append(f"{s['Series']}: {s['Provisional or other']:,} of {s['Readings']:,} readings are not "
                           f"approved, so they are derived, not ground truth.")
        start_utc = local_midnight_utc(first_day, self.zone)
        for c in series:
            if c.details.get("computation_period_identifier") == PERIOD_INSTANTANEOUS and c.first_utc \
                    and c.first_utc > start_utc:
                out.append(f"{c.site_id} {c.label}: instantaneous readings start {utc_text(c.first_utc)} UTC, after "
                           f"the window starts. Daily values may cover the earlier days.")
        if choices["method"] != alignment.METHOD_NEAREST:
            out.append(f"Alignment is {choices['method']}, which computes values, so no aligned instantaneous value "
                       f"is ground truth. Use Nearest reading for ground truth.")
        out.append("No human-annotated images are included.")
        if not choices["run_quality"]:
            out.append("Images were not quality checked.")
        return out

    def _description(self, folder, name, sample_id, created, window, cams, series, images, column_specs,
                     host, host_ver):
        files = []
        enc = {".csv": "text/csv", ".json": "application/json", ".html": "text/html", ".txt": "text/plain",
               ".xml": "application/xml", ".rq": "application/sparql-query"}
        for p in sorted(folder.rglob("*")):
            if not p.is_file() or p.name in ("ro-crate-metadata.json",):
                continue
            rel = p.relative_to(folder).as_posix()
            if rel.startswith("images/") and p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                continue
            kind = "raw" if rel.startswith("raw/") else (
                "ground_truth" if rel.startswith("ground_truth/") else (
                    "derived" if rel.startswith("derived/") else "data"))
            files.append({"id": manifests.slug(rel), "path": rel, "encoding": enc.get(p.suffix.lower(),
                                                                                       "application/octet-stream"),
                          "sha256": sha256_file(p), "size": p.stat().st_size, "kind": kind,
                          "description": self._file_description(rel)})
        file_sets = []
        for c in cams:
            sub = images[images["Camera ID"] == c.id] if not images.empty else images
            file_sets.append({"id": f"images_{manifests.slug(c.id)}", "folder": f"images/{safe_name(c.id)}/",
                              "includes": f"images/{safe_name(c.id)}/*.jpg", "encoding": "image/jpeg",
                              "count": len(sub), "checksum_file": f"images/{safe_name(c.id)}/Image_Checksums.csv",
                              "description": f"Images from USGS HIVIS camera {c.id} ({c.label})."})
        key_cols = [
            {"name": "Camera ID", "type": "text", "role": None, "description": "USGS HIVIS camera ID."},
            {"name": "Image File", "type": "text", "role": None, "description": "Image file name."},
            {"name": "Image Path", "type": "text", "role": None, "description": "Image path inside the sample."},
            {"name": "Image Time (UTC)", "type": "text", "role": None, "description": "Capture time, UTC."},
            {"name": "Image Time (Local)", "type": "text", "role": None, "description": f"Capture time, {self.zone_name}."},
            {"name": "Local Date", "type": "text", "role": None, "description": "Capture date, local."},
            {"name": "QC Pass", "type": "bool", "role": "Derived", "description": "Passed the image quality check."},
            {"name": "QC Result", "type": "text", "role": "Derived",
             "description": "'Nominal', the failing checks, or 'Not checked'."},
        ]
        tables = []
        if not images.empty:
            tables.append({"file_id": manifests.slug("aligned/Image_Sensor_Table.csv"),
                           "description": "One row per image with the matched sensor values and their labels.",
                           "columns": key_cols + column_specs})
        host_license = self.s["license_url"]
        sites = {}
        for c in series + cams:
            if c.site_id and c.site_id not in sites:
                sites[c.site_id] = {"site_id": c.site_id, "uri": c.geoconnex_uri, "name": c.site_id,
                                    "lat": c.lat if c.kind == KIND_SENSOR else None,
                                    "lon": c.lon if c.kind == KIND_SENSOR else None}
        return {
            "name": name,
            "description": (f"Images from {len(cams)} USGS HIVIS camera(s) and {len(series)} USGS sensor series near "
                            f"{self.location[0]}, matched in time, from {window[0]} to {window[1]}. Each matched "
                            f"value is labelled ground truth or derived."),
            "sample_id": sample_id, "url": self.s["sample_url"] or f"urn:uuid:{sample_id}",
            "cite_as": (f"{self.s['creator_name'] or 'Unknown'} ({created:%Y}). {name}. Smart Sample "
                        f"{self.s['sample_url'] or 'urn:uuid:' + sample_id}."),
            "license": host_license, "license_name": self.s["license_name"],
            "version": PLUGIN_VERSION, "created_utc": iso_utc(created), "build_started_utc": iso_utc(self.started),
            "creator": self.s["creator_name"] or "Unknown", "creator_is_person": bool(self.s["creator_is_person"]),
            "publisher": self.s["publisher_name"], "publisher_url": self.s["publisher_url"],
            "keywords": list(self.s["keywords"]),
            "location": {"label": self.location[0], "lat": self.location[1], "lon": self.location[2]},
            "time_window": [window[0].isoformat(), window[1].isoformat()],
            "sources": SOURCES, "sites": list(sites.values()),
            "files": files, "file_sets": file_sets, "tables": tables,
            "software": {"name": PLUGIN_NAME, "version": PLUGIN_VERSION, "host": host, "host_version": host_ver},
        }

    @staticmethod
    def _file_description(rel):
        fixed = {
            "README.txt": "What the sample is and how to use it.",
            "Fitness_Report.html": "Coverage, gaps, suggestions, choices, ground truth and limits.",
            "Provenance.json": "Every request, setting, suggestion and choice.",
            "croissant.json": "Croissant manifest.",
            "aligned/Image_Sensor_Table.csv": "One row per image with the matched sensor values and their labels.",
            "aligned/Series_Key.csv": "What each sensor column prefix in the aligned table is.",
        }
        if rel in fixed:
            return fixed[rel]
        if rel.startswith("sensors/"):
            return "Every reading of one sensor series in the window, with its value type."
        if rel.startswith("ground_truth/sensors/"):
            return "The readings of one sensor series that are ground truth."
        if rel.startswith("derived/quality_flags/"):
            return "Image quality check results (derived)."
        if rel.startswith("images/") and rel.endswith("Image_Checksums.csv"):
            return "Size, SHA-256, S3 ETag and source URL of every image of one camera."
        if rel.startswith("raw/"):
            return "A response as returned by its source."
        return ""
