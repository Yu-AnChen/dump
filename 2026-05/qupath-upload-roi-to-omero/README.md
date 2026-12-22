# QuPath ↔ OMERO ROI scripts

Two QuPath scripts that copy ROIs between QuPath and OMERO. They need QuPath 0.6 or 0.7 and
access to the OMERO server's ICE port (4064).

| File | What it does |
| --- | --- |
| `send_rois_to_omero.groovy` | Uploads the objects of the open image to OMERO |
| `pull_rois_from_omero.groovy` | Downloads ROIs: into the open image, or many images to GeoJSON |
| `check_roi_conversion.groovy` | Checks downloaded GeoJSON files against their OME-XML |
| `check_shared.py` | For developers: checks the code shared by the two scripts is identical |
| `DECISIONS.md` | Why the scripts work the way they do |

To run a script, drag it into the QuPath window and click **Run**.

## First run and login

- The first run downloads `ome-omero-roitool` (~77 MB) and a Java runtime (~50 MB) into the
  QuPath user directory. Later runs reuse them.
- Log in with your OMERO username and password. The password is never saved; a session key is,
  and it is reused until it expires. The script asks for the longest idle time the server allows,
  by default 100 minutes; the log says how long you got. If that fails, it is about 10 minutes.
- Always enter the OMERO **web** host. If the server uses a different host for ICE, the script
  asks for it once and remembers it.
- One server is remembered at a time.

## Upload ROIs

1. Open the image in QuPath and run `send_rois_to_omero.groovy`.
2. Paste the OMERO image link. The host and image ID are filled in from it.
3. If the image has no objects, choose a GeoJSON file to upload instead.

Polygon holes are written as separate `Exclude` ROIs, which Pageant understands. Set
`HOLE_MODE = "union"` at the top of the script to keep them inside the object's own ROI.

**Uploading only ever adds.** If you download, edit and upload again, delete the old ROIs in OMERO,
or the next download returns both copies.

Not uploaded: measurements, and which object is inside which.

## Download into the open image

1. Open the image in QuPath and run `pull_rois_from_omero.groovy`.
2. Paste the OMERO image link. Tick *Delete existing objects* to replace rather than add.

## Download many images to GeoJSON

1. Make a CSV with one image per line: an output name and an OMERO link (or image ID). A header
   line is fine. The columns can be in either order; any further columns are ignored.

   ```
   Name,Link
   slide-001,https://omero.example.org/pathviewer/viewer/#?slide=1234
   slide-002,https://omero.example.org/pathviewer/viewer/#?slide=1235
   ```

2. Run `pull_rois_from_omero.groovy` with **no image open**. Choose the CSV, then the output
   folder, and log in if asked.

Each image gives a `<name>.geojson` and the `<name>.ome.xml` it came from. Progress is shown in
the script log, and a summary at the end lists images without ROIs and any failures.

- **Run it again** after a failure or an expired login: images that already have a GeoJSON are
  skipped. To download one again, delete its GeoJSON first.
- **"No ROIs"** can also mean the image ID does not exist, so check any you did not expect.
- All images in one CSV must be on the same server.

Then check the result (see [Command line](#command-line)). The check needs each `.ome.xml` next to its
`.geojson`.

## What to expect from downloaded ROIs

| In OMERO | In QuPath |
| --- | --- |
| ROI named `Exclude` | Its own object, with class `Exclude`. The regions under it are not changed |
| Polygon hole, from an upload | Put back into its polygon. Uploads made before 2026-12-22 lack the information, so their holes come back as `Exclude` objects |
| ROI name | Class, except `Annotation`, PathViewer's default (see `GENERIC_ROI_NAMES`) |
| Label on the shape | Object name |
| Several polygons in one ROI | One object |
| Rectangle or ellipse drawn in PathViewer | Usually a polygon, on purpose: about 0.07% less area for an ellipse, and no longer editable as one |
| ROI drawn on several Z or T planes | One object per plane |
| ROI without a Z or T (all planes) | On plane 0 |
| Text label | A point, with the text as its name. Uploading it again makes it a point |
| Description typed by a person | The object's description |
| Arrowheads, fill, font and line style | Not kept |
| Outline that crosses itself | Every loop is kept |
| Zero-size shape (stray click) | Dropped |
| Class, name and metadata from an upload | Restored. A ROI name or label changed in OMERO since then wins |
| Cells | Two plain detections, "cell boundary" and "cell nucleus" |
| Masks | Not supported |

Whatever reads the GeoJSON has to apply the Excludes. To match Pageant, leave out every cell whose
centroid is inside one.

Only the ROI *name* makes an Exclude. A ROI named `Include` with the label "Exclude" stays an
`Include`. Fix mistakes like that in OMERO, then download the image again.

## Command line

`QuPath` stands for the full path to the program, for example
`/Applications/QuPath-0.7.0-arm64.app/Contents/MacOS/QuPath-0.7.0-arm64`. Each argument needs its
own `-a`. Downloads never ask for a login here, so log in once inside QuPath shortly before.

```
# Many images
QuPath script pull_rois_from_omero.groovy -a --batch -a images.csv -a --out -a folder

# One image
QuPath script pull_rois_from_omero.groovy -a --id -a 1234 -a --xml -a out.ome.xml -a --geojson -a out.geojson

# Convert a saved OME-XML, without OMERO
QuPath script pull_rois_from_omero.groovy -a --file -a in.ome.xml -a --geojson -a out.geojson

# Check every GeoJSON in a folder against its OME-XML
QuPath script check_roi_conversion.groovy -a folder
```

## Troubleshooting

| Problem | What to do |
| --- | --- |
| Timed out | Downloads take about 0.2 s per ROI. Raise `ROITOOL_TIMEOUT_SEC` for more than ~9000 ROIs |
| Out of memory | Raise `SUBPROCESS_HEAP` |
| "ICE host unreachable" | Enter the server's ICE host, or set `OMERO_ICE_HOST` |
| Login keeps failing | Delete `.omero_qupath_creds` in the QuPath user directory |

These settings are at the top of both scripts.

## For developers

After changing a script, run both self-tests and the round-trip check (no OMERO or image needed). After changing a block
marked `SHARED`, copy it to the other script and run `check_shared.py`.

```
QuPath script pull_rois_from_omero.groovy -a --selftest
QuPath script send_rois_to_omero.groovy -a --selftest
QuPath script check_roundtrip.groovy -a <folder with the scripts>
python check_shared.py
```
