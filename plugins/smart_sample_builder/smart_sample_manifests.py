#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John Edward Stranzl, Jr.
# Affiliation(s): University of Nebraska-Lincoln
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

# smart_sample_manifests.py
#
# Smart Sample Builder: the machine-readable manifests. Both are written from one internal
# description of the sample (built in smart_sample_core.py), so they never disagree.
#   croissant.json            Croissant 1.0 (MLCommons): files and record sets for ML tools
#   ro-crate-metadata.json    RO-Crate 1.1: files, sites, licenses and how the sample was made
#
# Every column of the aligned table is described with its role: Ground truth, Derived, or
# a key column. The aligned table also labels each value itself, because whether a value is
# ground truth depends on the reading (its approval status), not only on the column.

import re

CROISSANT_CONFORMS_TO = "http://mlcommons.org/croissant/1.0"
CROISSANT_CONTEXT = {
    "@language": "en",
    "@vocab": "https://schema.org/",
    "citeAs": "cr:citeAs",
    "column": "cr:column",
    "conformsTo": "dct:conformsTo",
    "cr": "http://mlcommons.org/croissant/",
    "rai": "http://mlcommons.org/croissant/RAI/",
    "data": {"@id": "cr:data", "@type": "@json"},
    "dataType": {"@id": "cr:dataType", "@type": "@vocab"},
    "dct": "http://purl.org/dc/terms/",
    "examples": {"@id": "cr:examples", "@type": "@json"},
    "extract": "cr:extract",
    "field": "cr:field",
    "fileProperty": "cr:fileProperty",
    "fileObject": "cr:fileObject",
    "fileSet": "cr:fileSet",
    "format": "cr:format",
    "includes": "cr:includes",
    "isLiveDataset": "cr:isLiveDataset",
    "jsonPath": "cr:jsonPath",
    "key": "cr:key",
    "md5": "cr:md5",
    "parentField": "cr:parentField",
    "path": "cr:path",
    "recordSet": "cr:recordSet",
    "references": "cr:references",
    "regex": "cr:regex",
    "repeated": "cr:repeated",
    "replace": "cr:replace",
    "samplingRate": "cr:samplingRate",
    "equivalentProperty": "cr:equivalentProperty",
    "sc": "https://schema.org/",
    "separator": "cr:separator",
    "source": "cr:source",
    "subField": "cr:subField",
    "transform": "cr:transform",
}
RO_CRATE_CONTEXT = "https://w3id.org/ro/crate/1.1/context"
RO_CRATE_SPEC = "https://w3id.org/ro/crate/1.1"

CROISSANT_TYPES = {"float": "sc:Float", "int": "sc:Integer", "text": "sc:Text", "bool": "sc:Boolean",
                   "date": "sc:Date", "datetime": "sc:DateTime"}


def slug(text):
    return re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_").lower() or "item"


# ======================================================================================================================
# Croissant
# ======================================================================================================================
def croissant(desc):
    distribution, record_sets = [], []

    for f in desc["files"]:
        if f["kind"] == "raw":
            continue
        distribution.append({
            "@type": "cr:FileObject",
            "@id": f["id"],
            "name": f["id"],
            "description": f["description"],
            "contentUrl": f["path"],
            "encodingFormat": f["encoding"],
            "sha256": f["sha256"],
            "contentSize": f"{f['size']} B",
        })
    for fs in desc["file_sets"]:
        distribution.append({
            "@type": "cr:FileSet",
            "@id": fs["id"],
            "name": fs["id"],
            "description": fs["description"],
            "encodingFormat": fs["encoding"],
            "includes": fs["includes"],
        })
        record_sets.append({
            "@type": "cr:RecordSet",
            "@id": f"{fs['id']}_records",
            "name": f"{fs['id']}_records",
            "description": f"One record per file in {fs['includes']}.",
            "field": [
                {"@type": "cr:Field", "@id": f"{fs['id']}_records/file_name", "name": "file_name",
                 "description": "Image file name; it carries the image's UTC capture time.",
                 "dataType": "sc:Text",
                 "source": {"fileSet": {"@id": fs["id"]}, "extract": {"fileProperty": "filename"}}},
                {"@type": "cr:Field", "@id": f"{fs['id']}_records/image", "name": "image",
                 "description": "The image.", "dataType": "sc:ImageObject",
                 "source": {"fileSet": {"@id": fs["id"]}, "extract": {"fileProperty": "content"}}},
            ],
        })

    for table in desc["tables"]:
        rs_id = f"{table['file_id']}_records"
        record_sets.append({
            "@type": "cr:RecordSet",
            "@id": rs_id,
            "name": rs_id,
            "description": table["description"],
            "field": [{
                "@type": "cr:Field",
                "@id": f"{rs_id}/{slug(c['name'])}",
                "name": slug(c["name"]),
                "description": f"{c['role']}: {c['description']}" if c.get("role") else c["description"],
                "dataType": CROISSANT_TYPES[c["type"]],
                "source": {"fileObject": {"@id": table["file_id"]}, "extract": {"column": c["name"]}},
            } for c in table["columns"]],
        })

    return {
        "@context": CROISSANT_CONTEXT,
        "@type": "sc:Dataset",
        "conformsTo": CROISSANT_CONFORMS_TO,
        "name": desc["name"],
        "citeAs": desc["cite_as"],
        "description": desc["description"],
        "identifier": desc["sample_id"],
        "url": desc["url"],
        "license": desc["license"],
        "version": desc["version"],
        "datePublished": desc["created_utc"],
        "creator": {"@type": "sc:Person" if desc["creator_is_person"] else "sc:Organization",
                    "name": desc["creator"]},
        **({"publisher": {"@type": "sc:Organization", "name": desc["publisher"]}} if desc["publisher"] else {}),
        "keywords": desc["keywords"],
        "spatialCoverage": {"@type": "sc:Place",
                            "geo": {"@type": "sc:GeoCoordinates", "latitude": desc["location"]["lat"],
                                    "longitude": desc["location"]["lon"]}},
        "temporalCoverage": f"{desc['time_window'][0]}/{desc['time_window'][1]}",
        "isBasedOn": [s["url"] for s in desc["sources"]],
        "distribution": distribution,
        "recordSet": record_sets,
    }


# ======================================================================================================================
# RO-Crate
# ======================================================================================================================
def ro_crate(desc):
    graph = [
        {"@id": "ro-crate-metadata.json", "@type": "CreativeWork",
         "conformsTo": {"@id": RO_CRATE_SPEC}, "about": {"@id": "./"}},
    ]
    parts = []
    for f in desc["files"]:
        parts.append({"@id": f["path"]})
        graph.append({"@id": f["path"], "@type": "File", "name": f["path"].rsplit("/", 1)[-1],
                      "description": f["description"], "encodingFormat": f["encoding"],
                      "contentSize": str(f["size"]), "sha256": f["sha256"]})
    for fs in desc["file_sets"]:
        parts.append({"@id": fs["folder"]})
        graph.append({"@id": fs["folder"], "@type": "Dataset", "name": fs["id"],
                      "description": f"{fs['description']} ({fs['count']} files; each file's SHA-256 is in "
                                     f"{fs['checksum_file']}).",
                      "encodingFormat": fs["encoding"]})

    places = [{"@id": "#location"}]
    graph.append({"@id": "#location", "@type": "Place", "name": desc["location"]["label"],
                  "geo": {"@id": "#location-geo"}})
    graph.append({"@id": "#location-geo", "@type": "GeoCoordinates",
                  "latitude": desc["location"]["lat"], "longitude": desc["location"]["lon"]})
    for site in desc["sites"]:
        sid = site["uri"] or f"#site-{slug(site['site_id'])}"
        places.append({"@id": sid})
        entity = {"@id": sid, "@type": "Place", "name": site["name"], "identifier": site["site_id"]}
        if site.get("lat") is not None:
            entity["geo"] = {"@id": f"{sid}#geo" if sid.startswith("http") else f"{sid}-geo"}
            graph.append({"@id": entity["geo"]["@id"], "@type": "GeoCoordinates",
                          "latitude": site["lat"], "longitude": site["lon"]})
        graph.append(entity)

    graph.append({"@id": desc["license"], "@type": "CreativeWork", "name": desc["license_name"]})
    graph.append({"@id": "#builder", "@type": "SoftwareApplication", "name": desc["software"]["name"],
                  "version": desc["software"]["version"],
                  "description": f"Running in {desc['software']['host']} {desc['software']['host_version']}."})
    sources = []
    for s in desc["sources"]:
        sources.append({"@id": s["url"]})
        graph.append({"@id": s["url"], "@type": "WebAPI" if s.get("api") else "WebSite", "name": s["name"],
                      "description": s["description"]})
    graph.append({"@id": "#build", "@type": "CreateAction", "name": "Smart Sample build",
                  "instrument": {"@id": "#builder"}, "object": sources, "result": {"@id": "./"},
                  "startTime": desc["build_started_utc"], "endTime": desc["created_utc"],
                  "description": "Every request, setting, suggestion and user choice is in Provenance.json."})

    root = {"@id": "./", "@type": "Dataset", "name": desc["name"], "description": desc["description"],
            "identifier": desc["sample_id"], "datePublished": desc["created_utc"],
            "license": {"@id": desc["license"]}, "keywords": ", ".join(desc["keywords"]),
            "spatialCoverage": places,
            "temporalCoverage": f"{desc['time_window'][0]}/{desc['time_window'][1]}",
            "isBasedOn": sources, "hasPart": parts,
            "creator": {"@id": "#creator"}, "author": {"@id": "#creator"}}
    if desc["publisher"]:
        root["publisher"] = {"@id": "#publisher"}
        org = {"@id": "#publisher", "@type": "Organization", "name": desc["publisher"]}
        if desc["publisher_url"]:
            org["url"] = desc["publisher_url"]
        graph.append(org)
    graph.insert(1, root)
    creator = {"@id": "#creator", "@type": "Person" if desc["creator_is_person"] else "Organization",
               "name": desc["creator"]}
    if desc["creator_is_person"] and desc["publisher"]:
        creator["affiliation"] = {"@id": "#publisher"}
    graph.append(creator)
    return {"@context": RO_CRATE_CONTEXT, "@graph": graph}
