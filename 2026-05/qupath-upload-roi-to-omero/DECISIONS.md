# QuPath ↔ OMERO ROI scripts: decision log

Why the scripts work the way they do, and what was tried and rejected. For how to use them, see
[README.md](README.md). Comments in the code refer to these numbers, so never renumber an entry: when a
decision changes, add a new one and update the old one's status.

## How it works today

- **Transfer:** both scripts move ROIs as OME-XML through `ome-omero-roitool`, over ICE port 4064. OMERO
  has no web API for writing ROIs (ADR-007, 008).
- **Running roitool:** as a separate process with a downloaded Java (ADR-009, 010, 026), stopped early on
  a fatal error or after a total time limit (ADR-016, 021).
- **Login:** through the web API. The session key is cached for one server; the password is never saved or
  put on a command line (ADR-012, 022, 028). The session is extended to the server's limit (ADR-033). The ICE host can differ from the web host (ADR-015, 024).
- **Push:** class → ROI name, object name → shape text (ADR-014); holes → `Exclude` ROIs (ADR-017).
  What pull needs to undo this is in each ROI's description (ADR-032).
- **Pull:** one object per ROI (ADR-020), with rotations applied (ADR-025) and self-crossing outlines
  repaired (ADR-031). Excludes keep their own class; holes go back into their polygon (ADR-030). Works on the open image or a batch (ADR-029).
- **Checks:** `--selftest` in both scripts, `check_roundtrip.groovy` for push → pull (ADR-032),
  `check_roi_conversion.groovy` for pulled files (ADR-025), and
  `check_shared.py` for the code both scripts share (ADR-023).

## Index

**Current**

- 007 · ROI write endpoint: iViewer `persist_rois` is unavailable; OMERO JSON API also ruled out
- 008 · ROI upload strategy: ome-omero-roitool via ICE/Blitz, integrated into QuPath script
- 009 · roitool runs as a subprocess, because ICE exits the JVM
- 010 · Java for roitool: download a JRE from Adoptium
- 012 · Log in through the web API; cache the session key, never the password
- 014 · Name/class mapping: ROI.name ← class, Shape.text ← name
- 015 · Split web/ICE hostname: OMERO_ICE_HOST config + connection-refused retry
- 016 · Subprocess hang fix: background reader thread + fatalSeen early kill
- 017 · Polygon holes as "Exclude" ROIs, for Pageant
- 019 · Pull ROIs with `roitool export`
- 020 · OME-XML → QuPath: one object per ROI, Exclude subtracted, Shape `Text` as name
- 021 · Time limit is for the whole run, not for silence
- 022 · Password goes to roitool on stdin, never on its command line
- 023 · One push script with `HOLE_MODE`; push/pull shared code kept identical by a check
- 024 · Failure handling learned on the HMS deployment (split web/ICE hosts)
- 025 · Apply shape `Transform`; check every GeoJSON against its OME-XML
- 026 · roitool runs as plain Java with a `lib/*` classpath (supersedes ADR-018)
- 027 · Headless batch pull: `--id` mode, a batch file, and script-version bookkeeping
- 028 · The session cache records its web host; another server starts fresh
- 029 · Batch pull built into the pull script
- 030 · Excludes keep their own class; only polygon holes are cut out
- 031 · Outlines that cross themselves keep every loop
- 032 · The ROI description carries what pull needs from push
- 033 · Ask for the longest session the server allows
- 034 · Which parts of the OME ROI schema are covered

**Superseded or abandoned**

- 001 · Propagate `properties.name` to ROI `Name` and shape `Text`
- 011 · ICE SSL plugin classloader conflict
- 013 · QuPath quit after a successful upload
- 018 · Windows: launch roitool without its `.bat`

**About other tools**

- 002 · Headless batch processing via standalone Groovy script, not QuPath CLI
- 003 · GeoJSON → OME-XML field mappings
- 004 · No dependency on QuPath PathObject model in headless script
- 005 · Ellipse recovery from polygon ring
- 006 · SSL certificate fix: patch QuPath OMERO extension, not system keystore

---

## ADR-001 · Propagate `properties.name` to ROI `Name` and shape `Text`

**Status:** Superseded by ADR-014

The original `OME_XML_export.groovy` (Glencoe Software, 2019) wrote only the class, to `ROI/@Name`, and
dropped the object's name. The first fix wrote the name to both `ROI/@Name` and shape `Text`, which
mixed up name and class. Storing the name only in the `qupath:name` MapAnnotation was rejected: tools
that read native OME-XML attributes would miss it.

---

## ADR-002 · Headless batch processing via standalone Groovy script, not QuPath CLI

**Scope:** `geojson_to_ome_xml.groovy`, a separate tool that is not in this folder

**Status:** Implemented as `geojson_to_ome_xml.groovy`

**Context:**  
The original script has two hard GUI dependencies that block headless execution:
- `QPEx.currentViewer.getOverlayOptions()` — requires an active QuPath viewer
- `Dialogs.promptToSaveFile(...)` — opens a file picker dialog

Three approaches were evaluated for batch GeoJSON → OME-XML conversion:

| Option | Approach | Verdict |
|--------|----------|---------|
| A | `QuPath script --image <img> myscript.groovy` | ❌ Requires an image to be open; awkward for GeoJSON-only workflows |
| B | `QuPath --headless script` with patched GUI calls | ⚠️ Still depends on QuPath runtime; harder to distribute |
| C | Pure Groovy script using OME jars from QuPath's `lib/app/` | ✅ Chosen |

**Decision:**  
Write `geojson_to_ome_xml.groovy` as a standalone script that:
- Reads GeoJSON directly (no QuPath objects, no GUI)
- Uses only OME Java libraries already bundled in QuPath (`lib/app/*.jar`)
- Accepts glob-pattern input and optional `--outdir` flag
- Runs via `groovy -cp "$QUPATH_LIB/*.jar" geojson_to_ome_xml.groovy *.geojson`

**Rationale:**  
The conversion is purely a data transformation (GeoJSON geometry + properties → OME-XML model).
QuPath's image-processing stack is not needed. Reusing the bundled jars avoids version mismatches
and extra downloads.

---

## ADR-003 · GeoJSON → OME-XML field mappings

**Scope:** `geojson_to_ome_xml.groovy`, a separate tool that is not in this folder

**Status:** Implemented in `geojson_to_ome_xml.groovy`

**Context:**  
QuPath's GeoJSON export has several non-standard extensions. The mappings below were established
by reading the original script and inspecting real exported files.

| GeoJSON field | OME-XML destination | Notes |
|---|---|---|
| `properties.name` | shape `Text`; `ROI/@Name` fallback when no class | See ADR-014 |
| `properties.classification.name` | `ROI/@Name`; shape `Text` fallback when no name | See ADR-014 |
| `properties.classification.color` | `StrokeColor` | Packed ARGB integer → R,G,B,A |
| `properties.color` | `StrokeColor` | Per-object override; takes priority over class color |
| `properties.objectType` | `qupath:is-annotation` / `qupath:is-detection` MapPairs | Also drives stroke width default |
| `properties.measurements` | `qupath:metadata:*` MapPairs | Supports both `{key:val}` and `[{name,value}]` forms |
| `feature.id` (UUID) | `qupath:id` MapPair | |
| `geometry.isEllipse: true` on Polygon | OME `Ellipse` | Bounding box recovered from polygon ring min/max |
| `geometry.isRectangle: true` on Polygon | OME `Rectangle` | Bounding box recovered from polygon ring |
| `Polygon` with holes | Outer ring + each hole as separate `Polygon` shapes in same `Union`; hole shapes have `.hole.` in their Shape ID | OME has no native hole concept; Pageant variant splits into an "Exclude" ROI instead — see ADR-017 |
| `MultiPolygon` | One `Polygon` shape per part in same `Union` | |
| `LineString` (2 pts) | OME `Line` | |
| `LineString` (>2 pts) | OME `Polyline` | |
| `Point` / `MultiPoint` | OME `Point` per coordinate | |

**Known gaps / not yet mapped:**
- `GeometryROI` (wand tool output) → mask encoding; present in GUI script but not ported to
  headless script because it requires `BufferedImage` / AWT rendering, which needs display context.

---

## ADR-004 · No dependency on QuPath PathObject model in headless script

**Scope:** `geojson_to_ome_xml.groovy`, a separate tool that is not in this folder

**Status:** Implemented

**Context:**  
The GUI script operates on QuPath's `PathROIObject` / `PathAnnotationObject` model, which is
populated by QuPath from GeoJSON on load. The headless script must parse GeoJSON directly.

**Decision:**  
Parse GeoJSON using Groovy's built-in `groovy.json.JsonSlurper`. No third-party JSON library
needed. All geometry and property extraction is done from the raw parsed map, not through QuPath
model objects.

**Implication:**  
The headless script is structurally different from the GUI script — they share the OME model
calls but diverge in how they obtain geometry and properties. This is intentional and not a bug.

---

## ADR-005 · Ellipse recovery from polygon ring

**Scope:** `geojson_to_ome_xml.groovy`, a separate tool that is not in this folder

**Status:** Implemented

**Context:**  
QuPath exports ellipses as polygon approximations (96-point rings) with a `"isEllipse": true`
flag on the geometry object. OME-XML has a native `Ellipse` element. We want to round-trip
correctly.

**Decision:**  
Recover the bounding box from the polygon ring's coordinate min/max, then derive:
- `cx = (xmin + xmax) / 2`
- `cy = (ymin + ymax) / 2`
- `rx = (xmax - xmin) / 2`
- `ry = (ymax - ymin) / 2`

This matches what QuPath originally used to generate the approximated polygon.

**Rejected alternatives:**  
- Storing the polygon as-is — technically valid OME-XML, but loses the semantic "this is an
  ellipse" information and produces larger files.
- Fitting an ellipse to the ring points — unnecessarily complex; min/max is exact for
  axis-aligned ellipses, which is all QuPath produces.

---

## ADR-006 · SSL certificate fix: patch QuPath OMERO extension, not system keystore

**Scope:** the QuPath OMERO extension, not the scripts in this folder

**Status:** Implemented (patched extension JAR)

**Context:**  
The target OMERO server uses a self-signed or privately-signed TLS certificate. The QuPath OMERO
extension's `HttpClient` threw a `PKIX path building failed` error on every connection attempt.

Three approaches were evaluated:

| Option | Approach | Verdict |
|--------|----------|---------|
| A | Import the server's `.pem` into QuPath's bundled `cacerts` via `keytool` | ⚠️ Permission denied on macOS sealed app bundle; breaks on QuPath updates |
| B | Set `JAVA_OPTS=-Djavax.net.ssl.trustStore=...` to a custom truststore | ⚠️ Fragile; hard to guarantee QuPath picks it up at launch |
| C | Patch `RequestSender.java` to inject a trust-all `SSLContext` | ✅ Chosen |

**Decision:**  
Patch two locations in the extension source to inject a `createTrustAllSSLContext()` helper:
1. The main `httpClient` field — add `.sslContext(createTrustAllSSLContext())`
2. The temporary `httpClient` inside `isLinkReachable()` — same addition

Rebuild with `./gradlew clean build`, drag the new JAR from `build/libs/` onto QuPath.

**Why trust-all instead of importing the cert:**  
The OMERO server is on a trusted internal network. Importing the cert was blocked by macOS app
bundle permissions. Trust-all is acceptable for this controlled environment and avoids re-doing
the fix on every QuPath update.

**Warning:** Do not use the trust-all build against public/untrusted OMERO servers.

---

## ADR-007 · ROI write endpoint: iViewer `persist_rois` is unavailable; OMERO JSON API also ruled out

**Status:** Dead end — both HTTP paths are blocked; see ADR-008 for resolution

**Context:**  
After the SSL fix, sending ROIs from QuPath via the OMERO extension failed with a 404. The
Glencoe fork of the extension hardcodes `/iviewer/persist_rois/` as its only ROI write endpoint.

Investigation found no viable HTTP/REST path for writing ROIs to a stock OMERO server:

| Endpoint | Status | Reason |
|---|---|---|
| `/iviewer/persist_rois/` | ❌ 404 | iViewer not installed on target server |
| `POST /api/v0/m/rois/` | ❌ Not supported | OMERO JSON API only supports creating Projects, Datasets, Screens — not ROIs |
| `/webgateway/...` | ❌ Read-only | No write endpoint exists |

**Installing iViewer** was ruled out — no admin access to the target server.

**Patching `IViewerApi.java`** to redirect to `/api/v0/m/rois/` was started but abandoned when
the OMERO docs confirmed that endpoint does not support ROI creation at all.

**Key lesson:** There is no web-only path for writing ROIs to OMERO. The ICE/Blitz protocol
(port 4064) is the only supported write path for ROIs.

---

## ADR-008 · ROI upload strategy: ome-omero-roitool via ICE/Blitz, integrated into QuPath script

**Status:** Implemented as `send_rois_to_omero.groovy`

**Context:**  
After exhausting HTTP/REST options (ADR-007), the ICE/Blitz API on port 4064 is the only
supported write path for ROIs. Glencoe's `ome-omero-roitool` wraps this and accepts OME-XML as
input — which we already produce.

**Decision:**  
`send_rois_to_omero.groovy` is a self-contained QuPath script that:
1. Auto-downloads and caches `ome-omero-roitool` v0.2.7 (ZIP from GitHub) on first run,
   stored in the QuPath user directory — no manual install needed
2. Fills in the OMERO server host and image ID from the open image's URI or a pasted link
3. Passes `--key <session-key>` for auth — obtains an ICE session UUID via web login
   (`/api/v0/login/`) and caches it; see ADR-012 for the full auth flow
4. Exports all annotations + detections to a temp OME-XML (self-contained; no external script)
5. Calls `ome-omero-roitool import` as a subprocess
6. Cleans up the temp file on exit

**Why `--key` instead of `--user`/`--password`:**  
The web login endpoint returns an ICE session UUID that roitool accepts directly. This avoids
storing passwords on disk and avoids re-prompting on every run. See ADR-012.

**Why ICE port 4064 and not websockets:**  
The target server exposes port 4064. Websocket tunneling would require a different roitool
build configuration and was not needed.

**Rejected alternatives:**
- Direct ICE/Blitz from Groovy — requires adding OMERO client JARs to QuPath's classpath manually
- All web-based approaches — ruled out in ADR-007

---

## ADR-009 · roitool runs as a subprocess, because ICE exits the JVM

**Status:** Implemented in both scripts. Launch details: ADR-010 (which Java) and ADR-026 (command line)

**Context:**
When `ome-omero-roitool` finishes, its ICE client calls `System.exit()`. Run inside QuPath, that closes
QuPath.

**Decision:**
Run roitool as a separate Java process. The exit then ends only that process.

**Rejected alternatives:**

| Approach | Why not |
|---|---|
| Block the exit with a `SecurityManager` | Not available on the Java version QuPath 0.7 runs on |
| Load roitool inside QuPath on its own thread | ICE's class loading broke (ADR-011) and QuPath still quit (ADR-013) |
| Subprocess using QuPath's own Java | QuPath ships without a `java` program (ADR-010) |
| Subprocess using the system's Java | Users would have to install Java |

---

## ADR-010 · Java for roitool: download a JRE from Adoptium

**Status:** Implemented in the shared `provisioning` block

**Context:**
roitool needs a `java` program (ADR-009). QuPath's bundled runtime leaves it out. When QuPath starts
from the macOS Dock, `JAVA_HOME` is not set either, and `/usr/libexec/java_home` and `which java` only
work if the user has installed Java.

**Decision:**
Download a JRE from the Adoptium API on first use (~50 MB) and keep it in the QuPath user directory as
`jre-<version>-<os>-<arch>`. On macOS `java` is in `Contents/Home/bin`; elsewhere it is in `bin`.

---

## ADR-011 · ICE SSL plugin classloader conflict

**Status:** Abandoned along with running roitool inside QuPath (ADR-009)

ICE finds its SSL plugin through the thread's context classloader. With roitool loaded in a child
`URLClassLoader`, it could not see its own classes until the thread's context classloader was set to
that child loader. This applies to any library that finds plugins this way (JDBC, JNDI,
`ServiceLoader`).

---

## ADR-012 · Log in through the web API; cache the session key, never the password

**Status:** Implemented in the shared `session-cache` and `credentials` blocks. Amended by ADR-022,
ADR-024 and ADR-028

**Context:**
roitool's `--key` takes an ICE session key. We wanted to log in once without saving a password.

**Key discovery:**
OMERO's `/api/v0/login/` returns a `sessionUuid`, and that UUID **is** the ICE session key.

**Decision:**
1. Ask for the username and password, get a CSRF token from `/api/v0/token/`, then post to
   `/api/v0/login/`.
2. Save `web_host`, `ice_host`, `username` and `session_key` in `.omero_qupath_creds`, in the QuPath
   user directory.
3. Later runs use the saved key. When roitool rejects it, only the key is cleared, and the next run
   asks for a login.

**Limits:**
- The web API cannot tell whether an ICE key is still valid, so an expired key only shows when
  roitool fails.
- The ICE session expires after about 10 min idle by default, long before the web login does.
- If the web login fails, roitool logs in with the password itself (ADR-022) and no key is saved.

---

## ADR-013 · QuPath quit after a successful upload

**Status:** Resolved by ADR-009

The first working upload closed QuPath. Redirected stdout/stderr was suspected first, but the cause was
ICE calling `System.exit()` inside QuPath's own process.

---

## ADR-014 · Name/class mapping: ROI.name ← class, Shape.text ← name

**Status:** Implemented in `send_rois_to_omero.groovy`

**Context:**  
ADR-001's initial mapping collapsed name and class onto the same OME-XML field (`ROI/@Name` and
`shape/Text` both set to `path.getName()`). This means classification information was only
accessible via the MapAnnotation `qupath:class` key, not via native OME-XML attributes.

**Decision:**  
When both name and class are present, use each for the attribute it maps to most naturally:
- `ROI/@Name` ← `path.pathClass.name` (the classification label — shared across object type)
- shape `Text` ← `path.getName()` (the user-assigned name — unique per object)

When only one is present, use it for both attributes.

**Rationale:**  
`ROI/@Name` is a category label in most viewers (groups ROIs by type). `shape/Text` is a
per-shape annotation. Mapping class → ROI name and object name → shape text aligns with the
semantic intent of both fields and matches how downstream tools (including Pageant) interpret them.

**Rejected alternative:**  
Keeping ADR-001 mapping (name takes priority for both) — loses class information from native
OME attributes when an object has both name and class.

---

## ADR-015 · Split web/ICE hostname: OMERO_ICE_HOST config + connection-refused retry

**Status:** Implemented in both scripts; retry trigger widened and cache kept on expiry by ADR-024

**Context:**  
Some OMERO deployments expose the web frontend and ICE/Blitz service on different hostnames
(e.g. HMS: web = `omero.hms.harvard.edu`, ICE = `omero-app.hms.harvard.edu:4064`). The image
URL only contains the web hostname, but roitool needs the ICE hostname.

**Decision:**  
1. `OMERO_ICE_HOST` config constant at the top of the script — set once for a given deployment.
2. If unset, default to the hostname parsed from the image URL.
3. If the connection is refused, prompt the user for the correct ICE hostname and retry once.
4. On success, cache the effective ICE hostname alongside the session key so future runs use it
   automatically without prompting.

**Rejected alternative:**  
Requiring the user to always set `OMERO_ICE_HOST` explicitly — too much friction for users who
discover the mismatch only when the first run fails.

---

## ADR-016 · Subprocess hang fix: background reader thread + fatalSeen early kill

**Status:** Implemented in both scripts; fatal trigger widened by ADR-024

**Context:**  
When roitool fails with a fatal ICE error (e.g. `ConnectionRefusedException`), its daemon
threads keep the subprocess alive indefinitely — the process never exits on its own. The script
was hanging for the full 120-second timeout on every failed attempt.

**Decision:**  
- Stream subprocess output on a background reader thread (necessary anyway to prevent
  pipe-buffer deadlock on long output).
- Track an `AtomicBoolean fatalSeen` set when fatal error strings appear in the output
  (`ConnectionRefusedException`, `PermissionDeniedException`, `Connection refused`).
- In the polling loop, force-kill the subprocess 5 seconds after `fatalSeen` is true,
  rather than waiting for the full 120-second timeout.

**Result:**  
Failed connections are detected and killed within ~5 seconds instead of ~120 seconds.

---

## ADR-017 · Polygon holes as "Exclude" ROIs, for Pageant

**Status:** Implemented as `HOLE_MODE = "exclude"` (ADR-023). For hand-drawn Excludes see ADR-030

**Context:**
Pageant (Glencoe Software) analyses the cells inside OMERO ROIs. It treats a hole stored next to its
outline as another filled region. It does leave out every cell whose centroid is inside a ROI named
`Exclude`.

**Decision:**
Write an object's outline as one ROI and all its holes as a second ROI named `Exclude`, with the same
MapAnnotation as the object. The hole shapes keep `.hole.` in their Shape IDs, though
OMERO replaces those (ADR-032).

**Limit:**
Nothing links an Exclude to its object, so in Pageant a hole also leaves out the cells of any other
annotation inside it. That works as long as annotations do not overlap.

---

## ADR-018 · Windows: launch roitool without its `.bat`

**Status:** Superseded by ADR-026

roitool's `.bat` puts every jar on one command line, which exceeds `cmd.exe`'s limit of 8191 characters
("The input line is too long"). The first fix read the classpath out of the `.bat` into a Java
`@argfile`; ADR-026 replaced it with something simpler. Still worth knowing: `ProcessBuilder` needs real
`String`s, so convert Groovy GStrings first.

---

## ADR-019 · Pull ROIs with `roitool export`

**Status:** Implemented as `pull_rois_from_omero.groovy`

| Option | Verdict |
|---|---|
| QuPath OMERO extension's own ROI import | ❌ Not installed on the target machine, and does not know about `Exclude` ROIs |
| OMERO JSON API, `GET /api/v0/m/rois/?image=<id>` | ⚠️ Works, but needs a web session as well as the ICE key we already keep, and the two expire separately |
| `ome-omero-roitool export` | ✅ Same options, login and launch code as `import` |

Pull is a separate script rather than a direction switch on the push script. The code they have in
common is kept identical by a check (ADR-023).

---

## ADR-020 · OME-XML → QuPath: one object per ROI, Exclude subtracted, Shape `Text` as name

**Status:** Implemented in `pull_rois_from_omero.groovy`

**Context:**
roitool ships `QuPath.scripts/OME_XML_import.groovy` (Glencoe Software, 2019), which
already reads OME-XML into QuPath. It was not reused:

- it creates one QuPath object **per shape**, so a MultiPolygon written as one ROI with
  N polygon shapes returns as N separate objects rather than one
- it has no notion of the "Exclude" convention (ADR-017), so holes return as filled
  sibling objects
- it calls `path.setColorRGB(...)`, which no longer exists in QuPath 0.7 (`setColor`)

**Decision:** convert per OME ROI, not per shape.

| OME-XML | QuPath |
|---|---|
| All polygon shapes of one ROI | One object — rings unioned as JTS geometry, then `GeometryTools.geometryToROI` |
| ROI `Name="Exclude"` | Polygon hole from the push script: cut out of its polygon. Any other: an object with class `Exclude` (ADR-030) |
| Description starting with `qupath:` | Class, name, metadata, and which holes belong to which ROI (ADR-032) |
| Shape `Text` | Object name, unless it is what push wrote — the inverse of ADR-014 |
| ROI `Name` | Class, unless it is what push wrote, or generic (below) |
| `Label` | A point named after the text (ADR-034) |
| `Mask` | Skipped with a log line; roitool does not export masks |

**The Exclude asymmetry — bug found in testing** (history: OMERO replaces Shape IDs, so ADR-032 no
longer uses them)**:**
the push script preserves the `.hole.` naming in the Shape IDs *inside* the Exclude ROI.
A reader that classifies rings by Shape ID therefore files every shape of an Exclude ROI
as a hole, leaves that ROI with no exterior ring, and drops it silently: holes vanish and
the object's area comes back too large by exactly the area of the hole. **Within an
Exclude ROI, those rings are its own exteriors** — the `.hole.` marker is only meaningful
relative to the ROI that owned the hole. Guarded by a `--selftest` case that fails on
regression.

**PathViewer-authored ROIs** differ from anything the push script writes:

- no `MapAnnotation` at all — PathViewer stores its metadata as `XMLAnnotation` under the
  namespace `glencoesoftware.com/pathviewer/roi/settings`, so every `qupath:*` key is absent
- every drawn shape is named `Annotation`, which would otherwise become a QuPath class on
  every object pulled; `GENERIC_ROI_NAMES` drops it, while meaningful names such as
  Pageant's `Include` are kept as the class
- the user-visible label lives in Shape `Text` (e.g. `Hotspot1`), hence Text → name

---

## ADR-021 · Time limit is for the whole run, not for silence

**Status:** Implemented as `ROITOOL_TIMEOUT_SEC`, shared by push and pull (ADR-026)

**Context:**
The original limit of 120 s killed healthy exports. roitool prints nothing between "ROI export started"
and the finished file, so silence does not mean it is stuck.

| Measured on a LAN server | ROIs | Export | OME-XML | Import into QuPath |
|---|---|---|---|---|
| One image | 1118 | 244 s | 1.0 MB | 0.6 s |

**Decision:**
- Allow 1800 s in total, about 9000 ROIs at ~0.2 s each.
- Print a line every 30 s, so a slow run does not look stuck.
- Report a timeout as a timeout and name the setting to raise. Before, it looked like a crash.

Nearly all the time goes to fetching, so speeding up the import would gain nothing.

---

## ADR-022 · Password goes to roitool on stdin, never on its command line

**Status:** Implemented in both scripts (shared `roitoolAuthArgs` / `runRoitool`)

**Context:**
When the web login yields no session key (ADR-012), roitool authenticates with the password.
It was passed as `--password <pw>`, readable by every process on the machine through the
process list.

**Decision:**
roitool's `--password` is a picocli `interactive` option with arity `0..1` (read from the
roitool 0.2.7 jar). Given with no value, picocli prompts, and with no console it reads a line
from stdin. `runRoitool` writes the password to the subprocess's stdin and closes it.
`--password` must be the **last** argument: arity `0..1` would otherwise take the image ID as
its value.

**Verified:** roitool printed `Enter value for --password`, read stdin and went on to connect,
for both `export` and `import`.

---

## ADR-023 · One push script with `HOLE_MODE`; push/pull shared code kept identical by a check

**Status:** Implemented — `send_rois_to_omero.groovy` (replaces `send_rois_to_omero_pageant.groovy`),
`check_shared.py`

**Context:**
ADR-017 kept the Pageant variant as a separate file "to make each script independently
readable". The two push scripts differed only in where `addROI` puts interior rings, yet
shared ~770 lines — and the pull script copies another ~400 of them (ADR-019). In practice
fixes landed in one copy and not the others: on 2026-10-24 the base push script still had
every bug fixed that day in the other two (password on the command line, 120 s cap, silent
login fallback, whole cache deleted on expiry, hang on `null object proxy`).

**Decision:**
1. One push script. `HOLE_MODE = "exclude"` (Pageant, default) or `"union"` (the old base
   behaviour: `.hole.` shapes inside the object's own ROI). Any other value fails at start-up.
   `pull_rois_from_omero.groovy` reads both back into holes.
2. QuPath scripts cannot import each other, so the code push and pull both need lives between
   `// ==== SHARED BEGIN <name>` / `// ==== SHARED END <name> ====` markers in both files:
   `config`, `session-cache`, `provisioning`, `roitool-runner`, `omero-url`, `credentials`.
   `python check_shared.py` fails with a diff if any copy differs. Edit one, paste into the
   other, run the check.
3. `--selftest` on the push script asserts the OME-XML written for a square with a hole in
   both modes (ROI count, names, `.hole.` shapes per ROI).

**Rejected alternative:** a QuPath extension or shared `.groovy` library on the classpath —
real code sharing, but an install step for every user of what are drop-in scripts.

---

## ADR-024 · Failure handling learned on the HMS deployment (split web/ICE hosts)

**Status:** Implemented in the shared blocks of both scripts. Amends ADR-012, ADR-015, ADR-016.

HMS serves the web API at `omero.hms.harvard.edu` and ICE at `omero-app.hms.harvard.edu:4064`
(ADR-015). Each item below was a real failure there.

| Symptom | Cause | Fix |
|---|---|---|
| No session key cached; headless runs impossible | Host override pointed at the ICE host, so the web login timed out and the script **silently** fell back to password auth | Login failure shows a notification naming the URL and error; 15 s connect timeout; dialog field labelled *web* host |
| Export hung for the full timeout | `Obtained null object proxy` (a reachable host that is not Blitz — the web host) is not one of ADR-016's fatal strings; ICE threads keep the JVM alive | Any line starting `Exception in thread "main"` counts as fatal → killed 5 s later |
| No ICE-host prompt for that failure | ADR-015 retried only on *connection refused* | `null object proxy` also means "ICE host unreachable" → prompt + retry |
| ICE host re-prompted after every expiry | Session expiry deleted the whole cache file, ICE host included | Expiry clears only `session_key` |

All roitool outcomes go through one classifier, `roitoolFailure` → `null` / `timeout` /
`ice-unreachable` / `auth` / `failed`, used by the GUI paths of both scripts
(`reportRoitoolFailure`) and the headless pull path (ADR-027).

---

## ADR-025 · Apply shape `Transform`; check every GeoJSON against its OME-XML

**Status:** Implemented — `readShapes` in `pull_rois_from_omero.groovy`, `check_roi_conversion.groovy`

**Context:**
PathViewer stores rotated rectangles and ellipses as an axis-aligned shape plus a
`<Transform A00..A12>` child element. `readShapes` built ROIs from X/Y/Width/Height and never
read it. Nothing failed: the objects were plausible, just unrotated — up to ~4500 px off.
Found by eye on one image; the check below then found **9 of 29** images in the first batch
affected.

**Decision — the transform:**
Applied per the OME spec, `x' = A00·x + A01·y + A02`, `y' = A10·x + A11·y + A12`: to polygon
points before rings are assembled, and to the JTS geometry of every other shape. A transformed
rectangle or ellipse becomes a polygon (QuPath's rectangle/ellipse ROIs cannot rotate).
`--selftest` pins the convention with a 90° turn plus translation whose envelope differs if the
matrix were transposed. The inverse was considered: on LSP33010 both directions put a shape
corner past the image bounds, so bounds cannot decide; the spec direction is what OMERO's
viewers draw and was confirmed visually against OMERO.

**Decision — the check:** `check_roi_conversion.groovy <folder | file.ome.xml>` (QuPath CLI).
A geometry comparison alone could not have caught this: a test that also ignored `Transform`
agrees with the converter. So it does two things:
1. **Coverage** — every Shape attribute and child element must be listed as applied to
   geometry or deliberately ignored (style, IDs, planes). Anything else fails the file until
   someone decides what it means. Verified by deleting `Transform` from the applied list: the
   check then fails on LSP33010 even though the geometry agreed.
2. **Geometry** — rebuilds each shape from the raw XML (XmlSlurper, not `OMEXMLMetadata`) per
   the spec, groups them as ADR-020 describes, and matches GeoJSON features by Hausdorff
   distance (tolerance 1 px; ellipse polygonisation differs by ~0.1 px).

The batch file runs it over the output folder after every run.

**Later changes:** objects are paired by bounding box, which is faster. A difference that is nowhere
thicker than 2 px is accepted, because curves are turned into polygons differently here and in QuPath.
Zero-size shapes are ignored, files without a GeoJSON are counted as skipped, and a crash on one file
fails only that file. It also checks which objects have the class
`Exclude`. The check can repeat a mistake made in the converter, so when the rules change, work out the
expected result by hand in `--selftest` as well.

---

## ADR-026 · roitool runs as plain Java with a `lib/*` classpath (supersedes ADR-018)

**Status:** Implemented in the shared `provisioning` and `roitool-runner` blocks

**Context:**
ADR-018 worked around `cmd.exe`'s 8191-char limit by scraping `CLASSPATH` out of roitool's
`.bat`, with a jar-scan fallback, into a temporary `@argfile`; macOS/Linux went through the bash
launcher with `JAVA_HOME`/`JAVA_OPTS`/`PATH` set. Two launch paths, ~35 lines, plus a recursive
search for the launcher to find the install.

**Decision:**
Every OS runs `<jre>/bin/java -Xmx<SUBPROCESS_HEAP> -cp <roitool>/lib/* com.glencoesoftware.roitool.Main ...`.
The JVM launcher expands the `*` classpath wildcard itself, so the command line stays short
and there is no `.bat` to parse, no argfile, no environment to set. "Installed" means
`<roitool>/lib` exists. `-Xmx` is now applied on every OS (before, only via `JAVA_OPTS` on
macOS/Linux and the argfile on Windows).

Push and pull share one `ROITOOL_TIMEOUT_SEC` (1800 s, ADR-021) and the 30 s heartbeat; the push
script's 120 s cap is gone — at ~0.2 s per ROI it killed uploads of more than ~600 ROIs midway,
possibly leaving a partial upload. A push timeout now says so.

**Verified:** Windows, roitool 0.2.7 — export ran, connected to ICE, and its failure output was
classified correctly.

---

## ADR-027 · Headless batch pull: `--id` mode, a batch file, and script-version bookkeeping

**Status:** `--id` and `--file` are current; for new batches use ADR-029. Implemented — `pull_rois_from_omero.groovy --id`; batch file kept with the project
(`P205-.../YC-script/pull_rois_on_orion.bat`)

**Context:**
Pulling ~30 images by hand through the dialog was not practical, and calling roitool directly
from a `.bat` reintroduces the ADR-016 hang: on a fatal error its ICE threads keep the process
alive and the batch never moves on.

**Decision:**
- `--id <image id> --xml <out.ome.xml> [--geojson <out.geojson>]`: no image, no dialogs. Uses the
  cached ICE host and session key and the shared runner (5 s fatal kill, timeout), creates the
  output folders, and fails with an exception — QuPath exits 1 — with a specific message per
  `roitoolFailure` outcome. A rejected key is also cleared from the cache.
- `--file <in.ome.xml> [--geojson <out>]` converts an existing OME-XML without OMERO.
- The batch file runs one QuPath per image, skips images that already have a `.geojson`, logs
  OK/FAIL, and **stops the run** when the cached key has been cleared (every later image would
  fail the same way). It then runs `check_roi_conversion.groovy` over the output folder (ADR-025).
- **Bookkeeping:** each run writes `git hash-object` of the pull script to the log. In this
  repo, `git log --all --find-object=<hash>` names the commit that produced the outputs; no
  match means uncommitted code was used.

Log in once interactively before a batch: OMERO keys expire after ~10 min idle (ADR-012 note).

---

## ADR-028 · The session cache records its web host; another server starts fresh

**Status:** Implemented in the shared `session-cache` and `credentials` blocks

**Context:**
The cache held one ICE host and key but not which server they came from. Logging in to a
second server took the key from that server's web login, then sent it to the first server's
cached ICE host, which rejected it — clearing the key, so every run re-prompted.

**Decision:**
The cache stores `web_host`. When the web host being logged in to differs, the cached ICE
host and key are dropped (the username is kept as the prompt default). Caches written before
this have no `web_host`, so they count as a different server once: a split web/ICE server
re-prompts for its ICE host one time. Batch runs log the cached server with the script hash.
The cache still holds **one** server: log in to the right one before a batch.

---

## ADR-029 · Batch pull built into the pull script

**Status:** Implemented — Run with no image open, or `--batch <images.csv> --out <folder>`

**Context:**
A batch needed a separate shell or `.bat` file around `--id` (ADR-027), a login inside QuPath first, and
an open image just to reach that login. Starting QuPath once per image also added several seconds each.

**Decision:**
- With no image open, the script asks for a CSV and an output folder instead of showing an error.
- Each CSV line needs an OMERO link or image ID and an output name, in either order. The whole file is
  checked first; bad or repeated names, missing links or a second server stop it before anything is
  pulled.
- Images are pulled one at a time until one succeeds, which settles the ICE host and proves the login.
  The rest run four at a time (`BATCH_PARALLEL`). Conversion stays on one thread.
- One rejected image may just be private, so the batch carries on. Three in a row means the login
  expired: the batch stops and the key is cleared.
- Images with a GeoJSON are skipped, so running it again finishes the job. A GeoJSON gets its final name
  only once complete.

**Limit:** roitool may not distinguish an image without ROIs from one that does not exist, so the
summary lists both together.

---

## ADR-030 · Excludes keep their own class; only polygon holes are cut out

**Status:** Implemented in `pull_rois_from_omero.groovy` and `check_roi_conversion.groovy`. How a hole
is recognised: ADR-032

**Context:**
Pull was written to undo the push script's holes (ADR-017), so it cut every ROI named `Exclude` out of
the regions around it. People also draw Excludes by hand in PathViewer. Cutting those out changed the
outlines people drew, lost labels such as "Exclude, necrosis", and left slivers. Rectangle and ellipse
Excludes were not cut at all, and came back without a class.

**Decision:**

| `Exclude` ROI | In QuPath |
|---|---|
| Hole split off by the push script | Put back into its polygon: it was never an object of its own |
| Any other | An object with class `Exclude` and its own label; the regions under it are unchanged |

The first version recognised a hole by its `qupath:*` MapAnnotation. That never worked on a real
download; see ADR-032.

**Consequence:** whatever reads the result must apply the Excludes. Pageant leaves out cells whose
centroid is inside one.

**Stay true to the drawing:** pull does not tidy up what people drew. Tiny regions, and a ROI named
`Include` but labelled "Exclude", are kept. Mistakes are fixed in OMERO and pulled again.

**Rejected alternative:** cutting hand-drawn Excludes out of everything they overlap. It gives the same
cells, and works with tools that do not know about Excludes, but the drawings cannot be recovered from
the result.

---

## ADR-031 · Outlines that cross themselves keep every loop

**Status:** Implemented — `buildAreaGeometry` in `pull_rois_from_omero.groovy`

A hand-drawn outline can cross itself, like a figure-eight. The usual repair, `buffer(0)`, silently drops
loops drawn in the opposite direction; in one batch it lost up to 6.2 million px² from a single region.
JTS's `GeometryFixer` keeps them all. `--selftest` guards this with a bow-tie whose area is known.

---

## ADR-032 · The ROI description carries what pull needs from push

**Status:** Implemented in both scripts, 2026-12-22. Amends ADR-017, ADR-020 and ADR-030

**Context:**
Pull relied on the `qupath:*` MapAnnotation of each ROI and on `.hole.` in Shape IDs. Neither survives a
real trip: `roitool export` 0.2.7 writes the MapAnnotations but not which ROI they belong to, because its
query does not load the links, and it replaces every ID with OMERO's own. Holes came back as separate
Excludes, detections as annotations, and metadata was lost. The self-test missed it because its XML was
written by hand, with the link in it.

ROI name, ROI description and shape text do survive.

**Decision:** push writes `qupath:{json}` into the ROI description.

| Key | Use |
|---|---|
| the same `qupath:*` pairs as the MapAnnotation | class, name, annotation or detection, metadata |
| `qupath:link` | a new random ID for each uploaded object |
| `qupath:hole-of` | on a hole's `Exclude` ROI: the link of the object it belongs to |
| `qupath:hole-shapes` | `HOLE_MODE = "union"`: which shapes of the ROI are holes |
| `qupath:roi-name`, `qupath:text` | the name and text push wrote |

- **A change in OMERO wins.** If the ROI name or text no longer matches what push wrote, pull uses the
  current one.
- **A hole whose object was deleted** in OMERO comes back as an ordinary Exclude.
- **Earlier uploads** have no description, so their holes come back as Excludes until uploaded again.
- The MapAnnotation is still written, for other tools.

Also fixed: point annotations crashed push, which aborted the whole upload; `Tumor: Positive` lost its
first part; an object with only a name or only a class came back with both; an island inside a hole was
lost.

**Not solved:** upload only adds, so uploading what was downloaded duplicates it. Pageant still leaves
out cells on an island inside a hole, and in a hole inside an Exclude.

**Verified:** `check_roundtrip.groovy` runs both scripts' conversion code through three rounds, dropping
what the export drops. Two rounds through a real server also returned every object unchanged.

---

## ADR-033 · Ask for the longest session the server allows

**Status:** Implemented as `longerSession` in the shared `credentials` block. Amends ADR-012

**Context:**
The key from the web login expires after 10 min idle (`omero.sessions.timeout`). A user may ask for more,
up to `omero.sessions.max_user_time_to_idle`, by default 100 min.

**Decision:**
Right after the web login, open a second session with `createUserSession` at that limit, and cache its key
instead.

- OMERO only allows this once the password is confirmed (`setSecurityPassword`), so it cannot be done
  later from the cached key.
- It runs as a separate process, like roitool, because ICE can close QuPath (ADR-009). QuPath's own Groovy
  jar runs it; the password goes in on stdin (ADR-022).
- If anything fails, the normal session is used and the log says so. On a server with a separate ICE host,
  that includes the very first login, before the ICE host is known.
- The key is no longer printed to the script log.

**Trade-off:** anyone who can read `.omero_qupath_creds` can use the login for longer.

---

## ADR-034 · Which parts of the OME ROI schema are covered

**Status:** Implemented in `pull_rois_from_omero.groovy` and `check_roi_conversion.groovy`. Compared with
the 2016-06 schema; masks were left out of the comparison

| In the schema | Pull | Why |
|---|---|---|
| Polygon, Polyline, Line, Point | Same type in QuPath | |
| Rectangle, Ellipse | Same type, or a polygon if the shape has a `Transform` | See below |
| Label | A point, named after the text | QuPath has no text object |
| One ROI on several Z/T/C planes | One object per plane | A QuPath object is on one plane. They used to be merged onto the last one |
| `TheZ` or `TheT` missing, meaning all planes | Plane 0 | Same thing on a single-plane image. Revisit for stacks |
| ROI `Description` | The object's description | Unless it holds push's data (ADR-032). If that was edited until it no longer parses, it is kept as text |
| `MarkerStart`, `MarkerEnd` | Lost | QuPath's own arrows survive a round trip, but do not show in PathViewer |
| `FillRule="EvenOdd"` | Ignored; self-crossing outlines are filled (ADR-031) | Not seen in practice |
| Fill, font, dash and line width | Ignored | Display only |
| Annotations on a ROI or shape | Lost | roitool drops the links (ADR-032) |

**Rectangles and ellipses stay polygons (accepted loss):**
PathViewer writes a `Transform` on every rectangle and ellipse, even when it does nothing. In one batch of
178, one was really rotated, 101 were only moved or scaled, and 76 were unchanged. All become polygons. We
could keep the unrotated ones as they are, but the user of these scripts prefers polygons. An ellipse polygon has 100 sides and about 0.07% less area, and uploading it again makes it a polygon
in OMERO too.

**Check:** `check_roi_conversion.groovy` now also compares the plane and the description of every object.
