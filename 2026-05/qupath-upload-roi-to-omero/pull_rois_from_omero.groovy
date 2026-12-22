/**
 * pull_rois_from_omero.groovy
 *
 * Reverse of send_rois_to_omero.groovy: downloads ROIs from an OMERO
 * image and adds them to the current QuPath image as annotations/detections.
 *
 * Auth, host resolution, JRE provisioning and subprocess handling are the SHARED
 * blocks of send_rois_to_omero.groovy, kept identical by check_shared.py (ADR-023).
 * Only the roitool sub-command changes: "export" instead of "import".
 *
 * What this script does:
 *   1. Downloads and caches ome-omero-roitool (once, ~77MB)      — shared cache with the push script
 *   2. Downloads and caches a JRE from Adoptium (once, ~50MB)
 *   3. Extracts OMERO server host and image ID from the current image URI
 *   4. Resolves credentials: cached ICE session key → password prompt → web login
 *   5. Runs `ome-omero-roitool export` as a subprocess into a temp OME-XML file
 *   6. Converts the OME-XML back into QuPath objects:
 *        - all polygon shapes of one OME ROI → ONE QuPath object (restores MultiPolygon)
 *        - ROIs named "Exclude" become objects with class Exclude (ADR-030), except polygon
 *          holes from the push script, which go back into their polygon (ADR-017)
 *        - class, name and metadata of an uploaded object come from its description (ADR-032)
 *        - a ROI on several Z/T planes becomes one object per plane; a text label, a named
 *          point; a typed description, the object's description (ADR-034)
 *        - each shape's Transform is applied, e.g. PathViewer's rotated shapes (ADR-025)
 *   7. Cleans up the temp file
 *
 * Requirements:
 *   - QuPath 0.7 (uses PathClass.fromString / GeometryTools.geometryToROI)
 *   - An image open in QuPath to receive the objects, unless running a batch
 *   - OMERO ICE port 4064 reachable
 *
 * Offline / testing:
 *   --file <path.ome.xml>   skip OMERO entirely and import a local OME-XML (no image needed)
 *   --geojson <path>        with --file or --id: also write the objects as a GeoJSON FeatureCollection
 *
 * Batch: click Run with no image open, then choose a CSV (one image per line: an output
 * name and an OMERO link or image ID) and an output folder (ADR-029).
 *
 * Headless (no dialogs; needs a session key cached by one interactive run):
 *   --batch <images.csv> --out <folder>
 *   --id <image id> --xml <out.ome.xml> [--geojson <out.geojson>]   (ADR-027)
 *   --selftest              run the conversion checks, no network or image needed
 *   (pass via QuPath CLI:  QuPath script pull_rois_from_omero.groovy -a --selftest)
 */

// ── User-configurable ──────────────────────────────────────────────────────────
// ==== SHARED BEGIN config — keep identical in push/pull scripts (check_shared.py) ====
ROITOOL_VERSION  = "0.2.7"
OMERO_PORT       = 4064
JRE_VERSION      = "21"
// Set if your OMERO Blitz/ICE server has a different hostname than the web
// frontend. Leave as "" to use the cached host, else the image URL's host; a wrong
// host prompts once and the answer is cached (ADR-015).
OMERO_ICE_HOST   = ""
// Heap for the roitool subprocess. Images with many thousands of ROIs need more
// than the JVM default; raise if roitool dies with OutOfMemoryError.
SUBPROCESS_HEAP  = "4g"
// Total wall-clock budget for one roitool run. roitool prints NOTHING while it
// transfers, so this cannot be an idle timeout. Measured: 1118 ROIs took 244s to
// export from a LAN OMERO server, ~0.2s per ROI (ADR-021). Raise for huge images.
ROITOOL_TIMEOUT_SEC = 1800
// ==== SHARED END config ====

// ROI names that carry no classification meaning. PathViewer names every drawn shape
// "Annotation", which would otherwise become a QuPath class on every object pulled.
// Names not listed here (e.g. Pageant's "Include") still become the object's class.
GENERIC_ROI_NAMES = ["Annotation"]
// Images fetched at once in a batch; each runs its own Java process.
BATCH_PARALLEL = 4
// ──────────────────────────────────────────────────────────────────────────────

import java.net.URI
import java.net.URL
import java.util.concurrent.TimeUnit
import java.util.zip.*
import javafx.geometry.Insets
import javafx.scene.control.CheckBox
import javafx.scene.control.Label
import javafx.scene.control.PasswordField
import javafx.scene.control.TextField
import javafx.scene.layout.VBox
import loci.common.services.ServiceFactory
import loci.formats.services.OMEXMLService
import org.locationtech.jts.geom.Coordinate
import org.locationtech.jts.geom.Geometry
import org.locationtech.jts.geom.GeometryFactory
import org.locationtech.jts.geom.util.AffineTransformation
import org.locationtech.jts.geom.util.GeometryFixer
import qupath.fx.dialogs.FileChoosers
import qupath.lib.common.ColorTools
import qupath.lib.geom.Point2
import qupath.lib.gui.prefs.PathPrefs
import qupath.lib.objects.PathObject
import qupath.lib.objects.PathObjects
import qupath.lib.objects.classes.PathClass
import qupath.lib.regions.ImagePlane
import qupath.lib.roi.GeometryTools
import qupath.lib.roi.ROIs
import qupath.lib.scripting.QP

def scriptArgs = binding.hasVariable('args') ? (args as List) : []

// ── Self-test: hole reconstruction, no OMERO or image needed ───────────────────
if (scriptArgs.contains('--selftest')) {
    def gf = GeometryTools.getDefaultFactory()
    def square = { double x0, double y0, double x1, double y1 ->
        [[x0, y0], [x1, y0], [x1, y1], [x0, y1]].collect { new Coordinate(it[0], it[1]) } as Coordinate[]
    }

    // Rings: a hole is cut from the smallest outline around it, so an island in a hole survives
    assert buildAreaGeometry([square(0, 0, 100, 100)], [square(25, 25, 75, 75)], gf).with { [it.area, it.getNumInteriorRing()] } == [7500d, 1]
    assert buildAreaGeometry([square(0, 0, 100, 100), square(40, 40, 60, 60)], [square(25, 25, 75, 75)], gf).area == 7900d

    // A hand-drawn outline that crosses itself keeps both loops: a bow-tie of two
    // triangles, 100 and 25 px². buffer(0) would silently drop the smaller one.
    def bowtie = [[0, 0], [20, 0], [5, 15], [15, 15]].collect { new Coordinate(it[0] as double, it[1] as double) } as Coordinate[]
    assert Math.abs(buildAreaGeometry([bowtie], [], gf).area - 125d) < 1e-6 :
        "self-crossing outline lost a loop, area ${buildAreaGeometry([bowtie], [], gf).area}"

    // Batch CSV: header, link or bare ID, either column order, quotes, and each kind of mistake
    def fakeUrl = { String u -> def m = u =~ /^https:\/\/(\w+)\/.*slide=(\d+)/
        m.find() ? [host: m.group(1), baseUrl: "https://" + m.group(1), imageId: m.group(2)] : [:] }
    def good = parseBatchCsv('\uFEFFName,Link\r\nA-1,https://srv/#?slide=12\r\n34,"B, two"\r\n,\r\n', fakeUrl)
    assert good.problems == [] && good.rows*.name == ["A-1", "B, two"] && good.rows*.id == ["12", "34"] : "CSV: ${good}"
    assert good.rows*.host == ["srv", null] : "CSV hosts: ${good}"
    def bad = parseBatchCsv('1,a\n2,A\nx,y\n3,\n4,p/q', fakeUrl)
    assert bad.rows.size() == 1 && bad.problems.size() == 4 : "CSV problems: ${bad}"

    // End-to-end, in the form roitool really exports: OMERO's own IDs and no AnnotationRef
    def xml = File.createTempFile("pull_selftest_", ".ome.xml")
    xml.text = '''<?xml version="1.0" encoding="UTF-8"?>
<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06"
     xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <ROI ID="ROI-0" Name="Stroma">
    <Union>
      <Polygon ID="Shape:0:0" Points="0,0 100,0 100,100 0,100" TheZ="0" TheT="0" Locked="true"/>
    </Union>
    <Description>qupath:{"qupath:class":"Stroma","qupath:name":"region A","qupath:is-annotation":"true","qupath:is-detection":"false","qupath:metadata:note":"kept","qupath:link":"L0","qupath:roi-name":"Stroma","qupath:text":""}</Description>
  </ROI>
  <ROI ID="ROI-1" Name="Annotation">
    <Union>
      <Point ID="Shape:1:0" X="10" Y="20" TheZ="0" TheT="0" Text="dot 1"/>
    </Union>
  </ROI>
  <ROI ID="ROI-2" Name="Annotation">
    <Union>
      <Rectangle ID="Shape:2:0" X="0" Y="0" Width="10" Height="20" TheZ="0" TheT="0" Text="rot">
        <Transform A00="0" A01="-1" A02="100" A10="1" A11="0" A12="0"/>
      </Rectangle>
    </Union>
  </ROI>
  <ROI ID="ROI-3" Name="Include">
    <Union>
      <Rectangle ID="Shape:3:0" X="200" Y="200" Width="100" Height="100" TheZ="0" TheT="0" Text="core"/>
    </Union>
  </ROI>
  <ROI ID="ROI-4" Name="Exclude">
    <Union>
      <Rectangle ID="Shape:4:0" X="225" Y="225" Width="50" Height="50" TheZ="0" TheT="0" Text="Exclude"/>
    </Union>
  </ROI>
  <ROI ID="ROI-5" Name="Include">
    <Union>
      <Polygon ID="Shape:5:0" Points="25,25 75,25 75,75 25,75" TheZ="0" TheT="0" Text="in hole"/>
    </Union>
  </ROI>
  <ROI ID="ROI-0-exclude" Name="Exclude">
    <Union>
      <Polygon ID="Shape:9:0" Points="25,25 75,25 75,75 25,75" TheZ="0" TheT="0"/>
    </Union>
    <Description>qupath:{"qupath:hole-of":"L0"}</Description>
  </ROI>
</OME>'''
    def h = new qupath.lib.objects.hierarchy.PathObjectHierarchy()
    int n = importOmeXml(xml, h)
    // Uploads made before ADR-032 have no description, so a hole looks like any other Exclude
    xml.text = xml.text.replaceAll(/<Description>.*<\/Description>/, "")
    int nBare = importOmeXml(xml, new qupath.lib.objects.hierarchy.PathObjectHierarchy())
    xml.delete()
    assert nBare == 7 : "expected 7 objects without descriptions, got ${nBare}"
    assert n == 6 : "expected 6 objects (merged exterior, point, rotated rect, core, Exclude, in hole), got ${n}"
    def all = h.getAllObjects(false).findAll { it.hasROI() }
    def obj = all.find { it.getName() == "region A" }
    def g = obj.getROI().getGeometry()
    assert obj.isAnnotation()               : "expected an annotation"
    assert obj.pathClass?.name == "Stroma"  : "class lost: ${obj.pathClass?.name}"
    assert obj.getName() == "region A"      : "name lost: ${obj.getName()}"
    assert obj.isLocked()                   : "locked flag lost"
    assert obj.getMetadata()["note"] == "kept" : "metadata lost: ${obj.getMetadata()}"
    assert g.area == 7500d                  : "Exclude not re-subtracted: area ${g.area}"
    assert g.getNumInteriorRing() == 1      : "expected 1 hole, got ${g.getNumInteriorRing()}"

    def inHole = all.find { it.getName() == "in hole" }
    assert inHole?.getROI()?.getArea() == 2500d : "a region filling another object's hole must be left alone"

    // A PathViewer-style ROI: generic name must NOT become a class, and the label
    // must come from the shape's Text since there is no MapAnnotation.
    def pt = all.find { it.getROI().isPoint() }
    assert pt != null            : "point object missing"
    assert pt.pathClass == null  : "generic ROI name leaked into a class: ${pt.pathClass?.name}"
    assert pt.getName() == "dot 1" : "shape Text must become the name, got ${pt.getName()}"

    // A hand-drawn Exclude is an object of its own, and leaves the region under it alone
    def core = all.find { it.getName() == "core" }
    assert core?.getROI()?.getArea() == 10000d : "Include was changed, area ${core?.getROI()?.getArea()}"
    def excl = all.findAll { it.pathClass?.name == "Exclude" }
    assert excl.size() == 1 && excl[0].getROI().getArea() == 2500d && excl[0].getName() == "Exclude" : "Exclude: ${excl}"

    // Shape Transform: x' = A00*x + A01*y + A02, y' = A10*x + A11*y + A12. A 90° turn
    // plus x+100 maps the 10x20 rect to x in [80,100], y in [0,10]; a transposed
    // matrix would land elsewhere.
    def rot = all.find { it.getName() == "rot" }
    assert rot != null : "rotated rectangle missing"
    def env = rot.getROI().getGeometry().getEnvelopeInternal()
    assert [env.minX, env.maxX, env.minY, env.maxY] == [80d, 100d, 0d, 10d] :
        "Transform not applied correctly, envelope ${env}"

    // Several planes, a text label, a typed description, and an edited one that no longer parses
    def more = File.createTempFile("pull_selftest_", ".ome.xml")
    more.text = '''<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">
  <ROI ID="ROI:0" Name="Stack"><Union>
    <Polygon ID="Shape:0:0" Points="0,0 10,0 10,10" TheZ="0"/><Polygon ID="Shape:0:1" Points="50,0 60,0 60,10" TheZ="3"/>
    <Polygon ID="Shape:0:2" Points="70,0 80,0 80,10" TheZ="3"/></Union></ROI>
  <ROI ID="ROI:1" Name="Annotation"><Union><Label ID="Shape:1:0" X="10" Y="20" TheZ="2" Text="note"/></Union></ROI>
  <ROI ID="ROI:2" Name="Typed"><Union><Rectangle ID="Shape:2:0" X="0" Y="0" Width="5" Height="5"/></Union>
    <Description>by a person</Description></ROI>
  <ROI ID="ROI:3" Name="Edited"><Union><Rectangle ID="Shape:3:0" X="0" Y="0" Width="5" Height="5"/></Union>
    <Description>qupath:{"qupath:class":"x</Description></ROI>
</OME>'''
    def h2 = new qupath.lib.objects.hierarchy.PathObjectHierarchy()
    importOmeXml(more, h2); more.delete()
    def got = h2.getAllObjects(false).findAll { it.hasROI() }.groupBy { it.pathClass?.name }
    assert got["Stack"].collect { [it.getROI().getZ(), it.getROI().getArea()] }.sort { it[0] } == [[0, 50d], [3, 100d]] : "planes: ${got["Stack"]}"
    assert got[null].size() == 1 && got[null][0].getName() == "note" && got[null][0].getROI().isPoint() && got[null][0].getROI().getZ() == 2 : "label: ${got[null]}"
    assert got["Typed"][0].getDescription() == "by a person"
    assert got["Edited"][0].getDescription() == 'qupath:{"qupath:class":"x'

    println "selftest OK"
    return
}

boolean isWindows = System.getProperty("os.name").toLowerCase().contains("win")
def userDir = PathPrefs.userPathProperty().get() ?:
    new File(System.getProperty("user.home"), ".qupath-roitool").absolutePath
new File(userDir).mkdirs()

// ==== SHARED BEGIN session-cache — keep identical in push/pull scripts (check_shared.py) ====
// Session cache shared by the push and pull scripts (ADR-012): ICE host, username
// and session key — never the password.
def credsFile   = new File(userDir, ".omero_qupath_creds")
def cachedProps = new Properties()
if (credsFile.exists()) credsFile.withInputStream { cachedProps.load(it) }
// Web host the cached ICE host and key belong to; set by the credentials step (ADR-028)
def cacheWebHost = cachedProps.getProperty("web_host", "")

def saveCache = { String iceHost, String user, String key ->
    def props = new Properties()
    props.setProperty("web_host",    cacheWebHost ?: "")
    props.setProperty("ice_host",    iceHost ?: "")
    props.setProperty("username",    user ?: "")
    props.setProperty("session_key", key ?: "")
    credsFile.withOutputStream { props.store(it, "QuPath OMERO session cache — delete to reset") }
}
// ==== SHARED END session-cache ====

def argAfter = { String flag ->
    int i = scriptArgs.indexOf(flag)
    (i >= 0 && i + 1 < scriptArgs.size()) ? scriptArgs[i + 1] as String : null
}

// Imports an OME-XML into the open image, or a standalone hierarchy when headless,
// and writes --geojson <path> if given (coordinates are full-resolution pixels).
def importAndWrite = { File xml ->
    def target = QP.getCurrentHierarchy() ?: new qupath.lib.objects.hierarchy.PathObjectHierarchy()
    def added = importOmeXml(xml, target)
    print("Imported ${added} object(s) from ${xml.name}")
    def out = argAfter('--geojson')
    if (out) {
        QP.exportObjectsToGeoJson(target.getAllObjects(false).findAll { it.hasROI() }, out, "FEATURE_COLLECTION")
        print("Wrote ${out}")
    }
    if (target.is(QP.getCurrentHierarchy())) QP.fireHierarchyUpdate()
}

// ── Offline path: import a local OME-XML, skip everything OMERO ────────────────
if (argAfter('--file')) {
    def f = new File(argAfter('--file'))
    if (!f.exists()) throw new FileNotFoundException("No such file: ${f}")
    importAndWrite(f)
    return
}

// ==== SHARED BEGIN provisioning — keep identical in push/pull scripts (check_shared.py) ====
// ── Download helper ───────────────────────────────────────────────────────────
def downloadWithProgress = { url, dest, label ->
    print("Downloading ${label}...")
    def conn = new URL(url.toString()).openConnection()
    conn.connect()
    long total      = conn.contentLengthLong
    long downloaded = 0
    long nextReport = 5 * 1024 * 1024
    def buf = new byte[65536]
    conn.inputStream.withCloseable { is ->
        dest.withOutputStream { os ->
            int n
            while ((n = is.read(buf)) != -1) {
                os.write(buf, 0, n)
                downloaded += n
                if (downloaded >= nextReport) {
                    def mb      = (long)(downloaded / (1024 * 1024))
                    def totalMb = total > 0 ? " / ${(long)(total / (1024 * 1024))} MB" : " MB"
                    print("  ${mb}${totalMb}")
                    nextReport += 5 * 1024 * 1024
                }
            }
        }
    }
    print("  done (${String.format('%.1f', downloaded / 1024.0 / 1024.0)} MB)")
}

// ── Resolve roitool binary (ADR-008) ──────────────────────────────────────────
def toolDir = new File(userDir, "ome-omero-roitool-${ROITOOL_VERSION}")
def toolZip = new File(userDir, "ome-omero-roitool-${ROITOOL_VERSION}.zip")
// runRoitool starts roitool as plain Java on these jars; nothing else in the zip is used
def toolLib = new File(toolDir, "lib")

if (!toolLib.isDirectory()) {
    def downloadUrl = "https://github.com/glencoesoftware/ome-omero-roitool/releases/download/" +
                      "v${ROITOOL_VERSION}/ome-omero-roitool-${ROITOOL_VERSION}.zip"
    try {
        downloadWithProgress(downloadUrl, toolZip, "ome-omero-roitool v${ROITOOL_VERSION}")
        new ZipInputStream(new FileInputStream(toolZip)).withCloseable { zis ->
            def entry
            while ((entry = zis.nextEntry) != null) {
                def outFile = new File(userDir, entry.name)
                if (entry.directory) { outFile.mkdirs() }
                else { outFile.parentFile?.mkdirs(); outFile.withOutputStream { os -> os << zis } }
                zis.closeEntry()
            }
        }
        toolZip.delete()
        if (!toolLib.isDirectory()) {
            Dialogs.showErrorMessage("Install failed", "No ${toolLib} after extracting.")
            return
        }
        print("Downloaded roitool: ${toolDir.absolutePath}")
    } catch (Exception e) {
        Dialogs.showErrorMessage("Download failed", "Could not download ome-omero-roitool:\n${e.message}")
        return
    }
} else {
    print("Using cached roitool: ${toolDir.absolutePath}")
}

// ── Resolve Java: auto-downloaded Adoptium JRE (ADR-010) ──────────────────────
def osName    = System.getProperty("os.name").toLowerCase()
def osArch    = System.getProperty("os.arch").toLowerCase()
def adoptOs   = osName.contains("win") ? "windows" : osName.contains("mac") ? "mac" : "linux"
def adoptArch = (osArch.contains("aarch64") || osArch.contains("arm64")) ? "aarch64" : "x64"
def jreDirName  = "jre-${JRE_VERSION}-${adoptOs}-${adoptArch}"
def jreCacheDir = new File(userDir, jreDirName)
def jreExe    = new File(jreCacheDir, isWindows ? "bin/java.exe" : "bin/java")
def jreExeMac = new File(jreCacheDir, "Contents/Home/bin/java")
def javaHome  = null

if (jreExeMac.exists()) {
    javaHome = new File(jreCacheDir, "Contents/Home").absolutePath
    print("Using cached JRE (macOS): ${javaHome}")
} else if (jreExe.exists()) {
    javaHome = jreCacheDir.absolutePath
    print("Using cached JRE: ${javaHome}")
} else {
    def ext         = isWindows ? "zip" : "tar.gz"
    def downloadUrl = "https://api.adoptium.net/v3/binary/latest/${JRE_VERSION}/ga/${adoptOs}/${adoptArch}/jre/hotspot/normal/eclipse?project=jdk"
    def archiveFile = new File(userDir, "${jreDirName}.${ext}")
    try {
        downloadWithProgress(downloadUrl, archiveFile, "JRE ${JRE_VERSION} (${adoptOs}-${adoptArch})")
        print("Extracting JRE...")
        jreCacheDir.mkdirs()
        if (isWindows) {
            new ZipInputStream(new FileInputStream(archiveFile)).withCloseable { zis ->
                def entry
                while ((entry = zis.nextEntry) != null) {
                    def parts = entry.name.split("/", 2)
                    if (parts.length < 2 || !parts[1]) { zis.closeEntry(); continue }
                    def outFile = new File(jreCacheDir, parts[1])
                    if (entry.directory) { outFile.mkdirs() }
                    else { outFile.parentFile?.mkdirs(); outFile.withOutputStream { os -> os << zis } }
                    zis.closeEntry()
                }
            }
        } else {
            def GzipCI = Class.forName("org.apache.commons.compress.compressors.gzip.GzipCompressorInputStream")
            def TarAIS  = Class.forName("org.apache.commons.compress.archivers.tar.TarArchiveInputStream")
            def gzIn  = GzipCI.getDeclaredConstructor(InputStream).newInstance(new FileInputStream(archiveFile))
            def tarIn = TarAIS.getDeclaredConstructor(InputStream).newInstance(gzIn)
            tarIn.withCloseable {
                def entry
                while ((entry = tarIn.nextEntry) != null) {
                    if (!tarIn.canReadEntryData(entry)) continue
                    def parts = entry.name.split("/", 2)
                    if (parts.length < 2 || !parts[1]) continue
                    def outFile = new File(jreCacheDir, parts[1])
                    if (entry.directory) { outFile.mkdirs() }
                    else {
                        outFile.parentFile?.mkdirs()
                        outFile.withOutputStream { os ->
                            def buf = new byte[8192]; int n
                            while ((n = tarIn.read(buf)) != -1) os.write(buf, 0, n)
                        }
                        if (entry.mode & 0111) outFile.setExecutable(true, false)
                    }
                }
            }
        }
        archiveFile.delete()
        if (jreExeMac.exists()) {
            javaHome = new File(jreCacheDir, "Contents/Home").absolutePath
        } else if (jreExe.exists()) {
            javaHome = jreCacheDir.absolutePath
        } else {
            Dialogs.showErrorMessage("JRE install failed",
                "Could not find java binary after extracting.\nCheck the QuPath log for details.")
            return
        }
        print("JRE ready: ${javaHome}")
    } catch (Exception e) {
        Dialogs.showErrorMessage("JRE download failed",
            "Could not download JRE from Adoptium:\n${e.message}")
        return
    }
}
// ==== SHARED END provisioning ====

// ==== SHARED BEGIN roitool-runner — keep identical in push/pull scripts (check_shared.py) ====
// ── roitool subprocess (ADR-009/016/021/026) ─────────────────────────────────
// roitool runs as a subprocess so ICE's System.exit() kills only the child, not QuPath.

// The password never goes on the command line, where any process can read it.
// roitool's --password is a picocli interactive option: given with no value it reads
// the password from stdin (runRoitool's stdinText). It must come last, because its
// optional value (arity 0..1) would otherwise swallow the image ID.
def roitoolAuthArgs = { String key, String user, String imageId, String path ->
    key ? ["--key", key, imageId, path] : ["--username", user, imageId, path, "--password"]
}

// subcommand: "import" or "export". stdinText: the password when not using a key, else null.
// roitool runs as plain Java with the lib/* classpath wildcard on every OS: no launcher
// script, no cmd.exe line-length limit, no environment to set up (ADR-026).
def runRoitool = { String subcommand, String iceHost, List authArgs, String stdinText ->
    def java = new File(javaHome.toString(), isWindows ? "bin/java.exe" : "bin/java").absolutePath
    def cmd = [java, "-Xmx" + SUBPROCESS_HEAP, "-cp", new File(toolLib, "*").absolutePath,
               "com.glencoesoftware.roitool.Main",
               subcommand, "--server", iceHost, "--port", OMERO_PORT.toString()] + authArgs
    def proc = new ProcessBuilder(cmd*.toString()).redirectErrorStream(true).start()
    proc.outputStream.withWriter("UTF-8") { w -> if (stdinText != null) w.write(stdinText + "\n") }
    def output = new StringBuilder()
    // ICE threads keep the JVM alive after roitool's main thread dies, so the
    // process never exits on a fatal error; kill it 5s after one is seen (ADR-016).
    // Any uncaught main-thread exception counts, e.g. "Obtained null object proxy"
    // from a wrong ICE host, not just the named connection/auth errors.
    def fatalSeen = new java.util.concurrent.atomic.AtomicBoolean(false)
    def reader = Thread.start {
        proc.inputStream.eachLine { line ->
            print(line); output.append(line).append("\n")
            if (line.startsWith("Exception in thread \"main\"") ||
                    line.contains("ConnectionRefusedException") ||
                    line.contains("PermissionDeniedException") ||
                    line.contains("Connection refused"))
                fatalSeen.set(true)
        }
    }
    long startMs = System.currentTimeMillis()
    long nextTick = 30000
    boolean timedOut = false
    while (proc.isAlive()) {
        if (proc.waitFor(500, TimeUnit.MILLISECONDS)) break
        long elapsedMs = System.currentTimeMillis() - startMs
        // Heartbeat: roitool is silent while transferring, so without this a slow
        // run is indistinguishable from a hang (ADR-021).
        if (elapsedMs >= nextTick) {
            print("  ...roitool ${subcommand} still running (${(long)(elapsedMs / 1000)}s elapsed)")
            nextTick += 30000
        }
        long elapsedSec = elapsedMs / 1000
        if (elapsedSec > ROITOOL_TIMEOUT_SEC) { timedOut = true; break }
        if (elapsedSec > 5 && fatalSeen.get()) break
    }
    if (proc.isAlive()) proc.destroyForcibly().waitFor(5, TimeUnit.SECONDS)
    reader.join(2000)
    [exitCode: proc.isAlive() ? -1 : proc.exitValue(), output: output.toString(),
     timedOut: timedOut, elapsedSec: (long)((System.currentTimeMillis() - startMs) / 1000),
     iceHost: iceHost]
}

// null on success, else "timeout", "ice-unreachable" (refused, or a reachable host
// that is not a Blitz server, e.g. the web host: "null object proxy"), "auth"
// (rejected or expired key/password) or "failed".
def roitoolFailure = { Map result ->
    if (result.timedOut) return "timeout"
    if (result.exitCode == 0) return null
    def out = result.output.toLowerCase()
    if (out.contains("connectionrefused") || out.contains("connection refused") ||
            out.contains("null object proxy")) return "ice-unreachable"
    if (out.contains("permission") || out.contains("glacier") || out.contains("password check"))
        return "auth"
    return "failed"
}

// Interactive: on an unreachable ICE host, ask for the right one and retry once (ADR-015).
// The returned result's iceHost is the host actually used.
def runWithIceRetry = { String subcommand, String iceHost, List authArgs, String stdinText ->
    def result = runRoitool(subcommand, iceHost, authArgs, stdinText)
    if (roitoolFailure(result) != "ice-unreachable") return result
    def altHost = Dialogs.showInputDialog("ICE host unreachable",
        "Could not connect to ${iceHost}:${OMERO_PORT}.\n" +
        "Enter the correct ICE/Blitz hostname to retry\n" +
        "(set OMERO_ICE_HOST in the script header to avoid this prompt):",
        iceHost)
    if (!altHost?.trim()) return result
    print("Retrying with ICE host: ${altHost.trim()}")
    return runRoitool(subcommand, altHost.trim(), authArgs, stdinText)
}

// Interactive: explains a failed run. A rejected session key clears only the key,
// keeping the ICE host, so a split web/ICE server is not re-prompted (ADR-015).
def reportRoitoolFailure = { String failure, Map result, String action, String user, boolean usedKey ->
    if (failure == "timeout") {
        Dialogs.showErrorMessage("${action} timed out",
            "roitool was still running after ${result.elapsedSec}s and was stopped.\n" +
            (action == "Upload" ? "Some ROIs may already be on OMERO — check before re-running.\n" : "") +
            "\nRaise ROITOOL_TIMEOUT_SEC (${ROITOOL_TIMEOUT_SEC}s) at the top of the script and run again.")
    } else if (failure == "auth" && usedKey) {
        saveCache(result.iceHost, user, "")
        Dialogs.showWarningNotification("Session expired",
            "Session expired — cache cleared. Please run the script again to re-authenticate.")
    } else {
        Dialogs.showErrorMessage("${action} failed",
            "roitool exited with code ${result.exitCode}.\n\n${result.output.take(500)}")
    }
}
// ==== SHARED END roitool-runner ====

// ── Headless path: --id <image id> --xml <out.ome.xml> [--geojson <out.geojson>] ─
// For batch runs (pull_rois_on_orion.bat). Never prompts: uses the ICE host and
// session key cached by an interactive run, and fails with an exception (QuPath
// exits 1) instead of a dialog. Same 5s fatal-kill and timeout as the GUI path.
if (argAfter('--id')) {
    def id      = argAfter('--id')
    def xmlPath = argAfter('--xml')
    if (!xmlPath) throw new IllegalArgumentException("--id needs --xml <path>")
    def iceHost = OMERO_ICE_HOST ?: cachedProps.getProperty("ice_host", "")
    def key     = cachedProps.getProperty("session_key", "")
    if (!iceHost || !key)
        throw new IllegalStateException("No cached ICE host/session key in ${credsFile} — " +
            "run this script once inside QuPath to log in.")

    def xml = new File(xmlPath)
    xml.delete()
    // roitool will not create the output folder, and fails only after the whole fetch
    xml.absoluteFile.parentFile?.mkdirs()
    argAfter('--geojson')?.with { new File(it).absoluteFile.parentFile?.mkdirs() }
    print("Exporting OMERO image ${id} from ${iceHost} -> ${xml}")
    def result = runRoitool("export", iceHost, roitoolAuthArgs(key, null, id, xml.absolutePath), null)
    switch (roitoolFailure(result)) {
        case null: break
        case "timeout":
            throw new IllegalStateException("roitool still running after ${result.elapsedSec}s; " +
                "raise ROITOOL_TIMEOUT_SEC")
        case "auth":
            // Clear the key: the batch checks for it and stops, instead of every later
            // image failing the same way.
            saveCache(iceHost, cachedProps.getProperty("username", ""), "")
            throw new IllegalStateException("Session key rejected (expired?) — cache cleared. " +
                "Run this script inside QuPath to log in again.")
        case "ice-unreachable":
            throw new IllegalStateException("Cannot reach ICE server ${iceHost}:${OMERO_PORT} — " +
                "run this script inside QuPath once to set the ICE host.")
        default:
            throw new IllegalStateException("roitool export failed (exit ${result.exitCode})")
    }
    if (!xml.exists()) throw new IllegalStateException("roitool reported success but wrote no ${xml}")
    importAndWrite(xml)
    return
}

// ==== SHARED BEGIN omero-url — keep identical in push/pull scripts (check_shared.py) ====
def parseOmeroUrl = { String urlStr ->
    def result = [host: null, baseUrl: null, imageId: null]
    if (!urlStr) return result
    try {
        def u = new URI(urlStr)
        if (u.host) {
            result.host    = u.host
            result.baseUrl = u.scheme + "://" + u.host +
                (u.port > 0 && u.port != 443 && u.port != 80 ? ":${u.port}" : "")
        }
        // Search query string for image ID (webclient, iViewer)
        for (pattern in [[/[?&]show=image-(\d+)/, urlStr],
                         [/img_detail[\/=](\d+)/,  urlStr],
                         [/\/image[\/=](\d+)/,      urlStr],
                         [/[?&]images=(\d+)/,       urlStr]]) {
            def m = urlStr =~ pattern[0]
            if (m.find()) { result.imageId = m.group(1); break }
        }
        // PathViewer: image ID is in the fragment as "slide=<id>"
        if (!result.imageId && u.fragment) {
            def m = u.fragment =~ /slide=(\d+)/
            if (m.find()) result.imageId = m.group(1)
        }
    } catch (Exception ignored) {}
    return result
}
// ==== SHARED END omero-url ====

// ── Batch: a CSV of images → one GeoJSON each (ADR-029) ───────────────────────
// Click Run with no image open, or headless: --batch <images.csv> --out <folder>.
// batch stays null when pulling into the open image.
def hierarchy = QP.getCurrentHierarchy()
boolean headless = argAfter('--batch') != null
def batch  = null
def outDir = null
if (headless || hierarchy == null) {
    if (!headless && qupath.lib.gui.QuPathGUI.getInstance() == null)
        throw new IllegalStateException("No image open. Use --batch <images.csv> --out <folder>, --id or --file.")
    if (headless && !argAfter('--out')) throw new IllegalArgumentException("--batch needs --out <folder>")
    if (!headless && !Dialogs.showConfirmDialog("No image open: pull a batch?",
            "Pull the ROIs of many OMERO images into GeoJSON files.\n\n" +
            "Next, choose a CSV with one image per line (an output name and an OMERO link or\n" +
            "image ID), then the output folder. Images that already have a GeoJSON there are skipped.\n\n" +
            "To pull into an image instead, cancel and open it first.")) return

    def csv = headless ? new File(argAfter('--batch')) :
        FileChoosers.promptForFile("CSV of OMERO images", FileChoosers.createExtensionFilter("CSV files", "*.csv", "*.tsv", "*.txt"))
    if (csv == null) return
    batch = parseBatchCsv(csv.getText("UTF-8"), parseOmeroUrl)
    // The session cache holds one server (ADR-028)
    def hosts = batch.rows*.host.findAll { it }.unique()
    if (hosts.size() > 1) batch.problems << "links to more than one server: ${hosts.join(', ')}"
    if (!batch.rows && !batch.problems) batch.problems << "no images found"
    if (batch.problems) {
        def text = "Nothing was pulled. Fix ${csv.name} first:\n" + batch.problems.take(20).join("\n")
        if (headless) throw new IllegalArgumentException(text)
        Dialogs.showErrorMessage("Problems in the CSV", text)
        return
    }
    outDir = headless ? new File(argAfter('--out')) :
        FileChoosers.promptForDirectory("Folder for the GeoJSON files", csv.absoluteFile.parentFile)
    if (outDir == null) return
    outDir.mkdirs()
}

// ── Step 2: Which server and image ────────────────────────────────────────────
def omeroHost    = null
def omeroBaseUrl = null
def imageId      = null
def clearFirst   = null
if (batch) {
    def linked = batch.rows.find { it.host }
    omeroHost = linked?.host ?: (headless ? cacheWebHost :
        Dialogs.showInputDialog("OMERO web host", "The CSV has image IDs but no links. OMERO web host:", cacheWebHost)?.trim())
    omeroBaseUrl = linked?.baseUrl ?: "https://" + omeroHost
    imageId = "(${batch.rows.size()} images)"
    if (headless && (cacheWebHost != omeroHost || !cachedProps.getProperty("session_key")))
        throw new IllegalStateException("No cached login for ${omeroHost} — run this script once inside QuPath to log in.")
} else {
    def server      = QP.getCurrentServer()
    def imageUriStr = server?.getURIs()?.first()?.toString() ?: ""
    def parsed      = parseOmeroUrl(imageUriStr)
    omeroHost    = parsed.host
    omeroBaseUrl = parsed.baseUrl
    imageId      = parsed.imageId

    // Always confirm: the target image ID decides which ROIs land in this QuPath image,
    // and a wrong ID silently imports another slide's annotations.
    def urlField  = new TextField(imageUriStr)
    urlField.setPrefWidth(440)
    urlField.setPromptText("https://omero.server.com/pathviewer/viewer/#?slide=2161771")
    def hostField = new TextField(omeroHost ?: "")
    def idField   = new TextField(imageId   ?: "")
    clearFirst = new CheckBox("Delete existing objects in this image first")
    def vbox = new VBox(6,
        new Label("OMERO image URL (paste to auto-fill host + image ID):"), urlField,
        new Label("OMERO web host (override, e.g. omero.hms.harvard.edu — not the ICE host):"), hostField,
        new Label("Image ID (override):"),           idField,
        clearFirst)
    vbox.setPadding(new Insets(10))
    if (!Dialogs.showConfirmDialog("Pull ROIs from OMERO image", vbox)) return

    if (urlField.text.trim()) {
        def p = parseOmeroUrl(urlField.text.trim())
        if (p.host)    { omeroHost = p.host; omeroBaseUrl = p.baseUrl }
        if (p.imageId) { imageId   = p.imageId }
    }
    if (hostField.text.trim()) {
        omeroHost    = hostField.text.trim()
        omeroBaseUrl = "https://" + omeroHost
    }
    if (idField.text.trim()) imageId = idField.text.trim()
}

if (!omeroHost || !imageId) {
    Dialogs.showErrorMessage("Missing info", "Server host and Image ID are required.")
    return
}

// ── Step 3: Credentials (ADR-012) ─────────────────────────────────────────────
// ==== SHARED BEGIN credentials — keep identical in push/pull scripts (check_shared.py) ====
// The cache holds one server. On a different web host its ICE host and key are
// not used: the key would be sent to the old server and rejected (ADR-028).
if (cacheWebHost != omeroHost) {
    if (cachedProps.getProperty("ice_host")) print("Cached session is for ${cacheWebHost ?: 'another server'} — not used for ${omeroHost}")
    cachedProps.remove("ice_host")
    cachedProps.remove("session_key")
    cacheWebHost = omeroHost
}
def omeroIceHost = OMERO_ICE_HOST ?: (cachedProps.getProperty("ice_host", "") ?: omeroHost)
print("Web: ${omeroBaseUrl}  ICE: ${omeroIceHost}:${OMERO_PORT}  Image ID: ${imageId}")

def omeroUser = cachedProps.getProperty("username", "") ?: null
def omeroKey  = cachedProps.getProperty("session_key", "") ?: null
def omeroPass = null
// Note: ICE session keys cannot be validated here. The web API authenticates via
// Django session cookies; the ICE session UUID is a separate auth system on port 4064.
// There is no web endpoint that accepts an ICE UUID to check liveness — that would
// require the Blitz protocol itself, which is what roitool does. We proceed with the
// cached key and handle expiry in step 5 (roitool auth failure → clear cache → re-run).
//
// Importantly, the two sessions expire on independent clocks:
//   - ICE session: idle timeout controlled by omero.sessions.timeout (default 10 min)
//   - OMERO.web Django session: controlled by omero.web.session_cookie_age (default 24 h)
// A user can be fully logged in to the web UI while their ICE session UUID has already
// expired — hence the cached key may be stale even mid-browser-session.
if (omeroKey) print("Using cached session key for user: ${omeroUser}")

// Exchanges a fresh login for a session with the longest idle time the server allows a user
// (default 100 min instead of 10). OMERO only allows this right after the password is given, so
// it cannot be done later from the cached key. Runs as a subprocess: ICE can exit the JVM
// (ADR-009). Returns the new session key, or null to stay on the normal session (ADR-033).
def longerSession = { String iceHost, String key, String pass ->
    def code = File.createTempFile("omero_session_", ".groovy")
    try {
        code.setText('''
            def (host, port, key, pass) = System.in.readLines("UTF-8")
            try {
                def client = new omero.client(host, port as int)
                def sf = client.createSession(key, key)
                sf.detachOnDestroy()
                sf.setSecurityPassword(pass)
                def limit = null
                try { limit = sf.configService.getConfigValue("omero.sessions.max_user_time_to_idle") } catch (Exception e) {}
                long idle = limit ? limit as long : 6000000   // OMERO's default limit
                def now = sf.sessionService.getSession(key)
                if (idle > now.timeToIdle.value) {
                    def s = sf.sessionService.createUserSession(now.timeToLive.value, idle, sf.adminService.eventContext.groupName)
                    println "SESSION ${s.uuid.value} ${(long) (idle / 60000)}"
                }
            } catch (Throwable e) { println "FAILED ${e.class.simpleName}" }
            System.exit(0)
        ''', "UTF-8")
        def groovyJar = new File(GroovyObject.protectionDomain.codeSource.location.toURI()).absolutePath
        def proc = new ProcessBuilder([
            new File(javaHome.toString(), isWindows ? "bin/java.exe" : "bin/java").absolutePath,
            "-cp", groovyJar + File.pathSeparator + new File(toolLib, "*").absolutePath,
            "groovy.ui.GroovyMain", code.absolutePath]*.toString()).redirectErrorStream(true).start()
        proc.outputStream.withWriter("UTF-8") { it.write([iceHost, OMERO_PORT, key, pass].join("\n") + "\n") }
        if (!proc.waitFor(30, TimeUnit.SECONDS)) proc.destroyForcibly().waitFor(5, TimeUnit.SECONDS)
        def out = proc.inputStream.getText("UTF-8")
        def m = out =~ /SESSION (\S+) (\d+)/
        if (m.find()) { print("Login stays valid for ${m.group(2)} min of inactivity."); return m.group(1) }
        print("Could not extend the login (${(out =~ /FAILED \w+/).with { it.find() ? it.group() : 'no answer' }}); it expires after the server's default idle time.")
    } catch (Exception e) {
        print("Could not extend the login (${e.class.simpleName}); it expires after the server's default idle time.")
    } finally { code.delete() }
    return null
}

// Prompt if no valid key, then exchange username+password for an ICE session key
// via the OMERO JSON API login endpoint — so we never need to cache the password
if (!omeroKey) {
    def userField = new TextField(omeroUser ?: System.getProperty("user.name") ?: "")
    def passField = new PasswordField()
    def credBox = new VBox(6,
        new Label("OMERO username:"), userField,
        new Label("OMERO password:"), passField,
        new Label("(session key will be obtained and cached — password not stored)"))
    credBox.setPadding(new Insets(10))
    if (!Dialogs.showConfirmDialog("OMERO credentials", credBox)) return
    omeroUser = userField.text.trim()
    omeroPass = passField.text
    if (!omeroUser || !omeroPass) {
        Dialogs.showErrorMessage("Missing credentials", "Username and password are required.")
        return
    }

    // Exchange username+password for an ICE session key via /api/v0/login/
    // The returned eventContext.sessionUuid is the ICE session key usable with --key
    try {
        def trustAll = [new javax.net.ssl.X509TrustManager() {
            java.security.cert.X509Certificate[] getAcceptedIssuers() { [] as java.security.cert.X509Certificate[] }
            void checkClientTrusted(java.security.cert.X509Certificate[] c, String a) {}
            void checkServerTrusted(java.security.cert.X509Certificate[] c, String a) {}
        }] as javax.net.ssl.TrustManager[]
        def sslCtx = javax.net.ssl.SSLContext.getInstance("TLS")
        sslCtx.init(null, trustAll, new java.security.SecureRandom())
        def httpClient = java.net.http.HttpClient.newBuilder().sslContext(sslCtx)
            .connectTimeout(java.time.Duration.ofSeconds(15)).build()

        // Step 1: get CSRF token
        def tokenResp = httpClient.send(
            java.net.http.HttpRequest.newBuilder()
                .uri(java.net.URI.create("${omeroBaseUrl}/api/v0/token/"))
                .GET().header("Accept", "application/json").build(),
            java.net.http.HttpResponse.BodyHandlers.ofString())
        def csrfToken = (tokenResp.body() =~ /"data"\s*:\s*"([^"]+)"/)?.with { it.find() ? it.group(1) : null }
        def cookies   = tokenResp.headers().allValues("set-cookie").collect { it.split(";")[0] }.join("; ")

        // Step 2: POST login
        def loginBody = "username=${URLEncoder.encode(omeroUser, 'UTF-8')}" +
                        "&password=${URLEncoder.encode(omeroPass, 'UTF-8')}&server=1"
        def loginResp = httpClient.send(
            java.net.http.HttpRequest.newBuilder()
                .uri(java.net.URI.create("${omeroBaseUrl}/api/v0/login/"))
                .POST(java.net.http.HttpRequest.BodyPublishers.ofString(loginBody))
                .header("Content-Type", "application/x-www-form-urlencoded")
                .header("X-CSRFToken", csrfToken ?: "")
                .header("Cookie", cookies)
                .header("Referer", "${omeroBaseUrl}/api/v0/login/")
                .build(),
            java.net.http.HttpResponse.BodyHandlers.ofString())

        if (loginResp.statusCode() == 200) {
            // Parse sessionUuid from response: {"eventContext": {"sessionUuid": "xxxx-..."}}
            def sessionMatch = (loginResp.body() =~ /"sessionUuid"\s*:\s*"([a-f0-9\-]{36})"/)
            if (sessionMatch.find()) {
                omeroKey = sessionMatch.group(1)
                print("Logged in as ${omeroUser}.")
                omeroKey = longerSession(omeroIceHost, omeroKey, omeroPass) ?: omeroKey
                // Cache immediately so the next run skips the password prompt
                saveCache(omeroIceHost, omeroUser, omeroKey)
                print("Session key cached.")
            } else {
                print("Login succeeded but could not parse sessionUuid — will use password for this run.")
                print("Response: ${loginResp.body().take(200)}")
            }
        } else {
            Dialogs.showErrorMessage("Login failed",
                "Server returned HTTP ${loginResp.statusCode()}\n${loginResp.body().take(200)}")
            return
        }
    } catch (Exception e) {
        // Loud, not just printed: without a key nothing is cached, every run prompts
        // again, and headless pull runs cannot work. The usual cause is a host
        // override pointing at the ICE server, which does not serve the web API.
        def why = "${e.class.simpleName}${e.message ? ': ' + e.message : ''}"
        print("Web login to ${omeroBaseUrl} failed (${why}) — falling back to password auth with roitool.")
        Dialogs.showWarningNotification("No session key",
            "Web login to ${omeroBaseUrl} failed (${why}).\n" +
            "Continuing with password; no session key will be cached.\n" +
            "The host field must be the OMERO *web* host, not the ICE server.")
    }

    // If we got a key, save it; otherwise roitool will do its own auth with --password
    if (!omeroKey) {
        // Store username so next prompt pre-fills it, but no key
        saveCache(omeroIceHost, omeroUser, "")
    }
}
// ==== SHARED END credentials ====

// ── Batch run ─────────────────────────────────────────────────────────────────
if (batch) {
    if (!omeroKey && !omeroPass) {
        Dialogs.showErrorMessage("Authentication error", "No session key or password available — cannot export.")
        return
    }
    def fileFor = { row, String ext -> new File(outDir, row.name + ext) }
    def todo    = batch.rows.findAll { fileFor(it, ".geojson").length() == 0 }
    def counts  = [:]   // name → objects written
    def failed  = [:]   // name → reason
    def notRun  = []
    println("Batch: ${todo.size()} image(s) to pull, ${batch.rows.size() - todo.size()} already in ${outDir}")

    def export = { row, String iceHost, boolean mayAsk ->
        def xml = fileFor(row, ".ome.xml")
        xml.delete()
        (mayAsk ? runWithIceRetry : runRoitool).call("export", iceHost,
            roitoolAuthArgs(omeroKey, omeroUser, row.id, xml.absolutePath), omeroKey ? null : omeroPass)
    }
    // Converts one finished export; returns the roitool failure, or null
    def finish = { row, Map result ->
        def failure = roitoolFailure(result)
        try {
            if (failure) throw new IllegalStateException(failure == "auth" ? "login expired, or no access to this image" :
                failure == "failed" ? "roitool: " + (result.output.readLines().findAll { it.trim() } ?: ["no output"]).last().trim().take(200) :
                failure)
            def h = new qupath.lib.objects.hierarchy.PathObjectHierarchy()
            counts[row.name] = importOmeXml(fileFor(row, ".ome.xml"), h)
            // Rename when complete, so an interrupted run cannot leave half a file that a rerun skips
            def part = fileFor(row, ".part.geojson")
            QP.exportObjectsToGeoJson(h.getAllObjects(false).findAll { it.hasROI() }, part.absolutePath, "FEATURE_COLLECTION")
            java.nio.file.Files.move(part.toPath(), fileFor(row, ".geojson").toPath(),
                java.nio.file.StandardCopyOption.REPLACE_EXISTING)
        } catch (Exception e) {
            counts.remove(row.name)
            failed[row.name] = e.message ?: e.toString()
        }
        println("[${counts.size() + failed.size()}/${todo.size()}] ${row.name} (image ${row.id}): " +
            (failed[row.name] ? "FAILED, ${failed[row.name]}" : "${counts[row.name]} object(s)"))
        return failure
    }

    // One rejected image may just be private; three in a row means the login expired
    int rejected = 0, next = 0
    def iceHost  = omeroIceHost
    // One at a time until an image gets through: settles the ICE host and proves the login
    boolean ready = false
    while (!ready && rejected < 3 && next < todo.size()) {
        def result  = export(todo[next], iceHost, !headless)
        def failure = finish(todo[next++], result)
        if (failure == "ice-unreachable") {
            if (headless) throw new IllegalStateException("Cannot reach ICE server ${result.iceHost}:${OMERO_PORT} — " +
                "run this script inside QuPath once to set the ICE host.")
            reportRoitoolFailure(failure, result, "Export", omeroUser, omeroKey != null)
            return
        }
        iceHost = result.iceHost
        if (failure == "auth") rejected++
        else { ready = true; rejected = 0; saveCache(iceHost, omeroUser, omeroKey) }
    }

    def rest = todo.drop(next)
    def stop = new java.util.concurrent.atomic.AtomicBoolean(rejected == 3)
    def pool = java.util.concurrent.Executors.newFixedThreadPool(BATCH_PARALLEL)
    try {
        def exports = rest.collect { row ->
            pool.submit({ stop.get() ? null : export(row, iceHost, false) } as java.util.concurrent.Callable)
        }
        rest.eachWithIndex { row, i ->
            def r = exports[i].get()
            if (r == null) { notRun << row.name; return }
            rejected = finish(row, r) == "auth" ? rejected + 1 : 0
            if (rejected == 3) stop.set(true)
        }
    } finally {
        stop.set(true)
        pool.shutdownNow()
    }
    // Ask for a login next time if it expired, or if nothing got through to prove it still works
    if (notRun || (rejected && !counts)) saveCache(iceHost, omeroUser, "")

    def empty   = counts.findAll { it.value == 0 }.keySet()
    def summary = "Pulled ${counts.size()}, already there ${batch.rows.size() - todo.size()}, failed ${failed.size()}" +
        (notRun ? ", not run ${notRun.size()}" : "") + ".\nFolder: ${outDir}" +
        (empty  ? "\n\nNo ROIs (or no such image): ${empty.join(', ')}" : "") +
        (failed ? "\n\nFailed:\n" + failed.take(20).collect { k, v -> "${k}: ${v}" }.join("\n") : "") +
        (notRun ? "\n\nThe login probably expired. Run again to log in and pull the rest." :
         failed ? "\n\nRun again to retry the failed images." : "")
    println(summary)
    if (headless) { if (failed || notRun) throw new IllegalStateException("Batch incomplete, see the summary above") }
    else if (failed || notRun) Dialogs.showErrorMessage("Batch pull incomplete", summary)
    else Dialogs.showMessageDialog("Batch pull finished", summary)
    return
}

// ── Step 4: Export from OMERO via roitool subprocess ──────────────────────────
def tempXml = File.createTempFile("omero_rois_", ".ome.xml")
tempXml.deleteOnExit()
print("Exporting ROIs from OMERO image ${imageId}...")

if (!omeroKey && !omeroPass) {
    Dialogs.showErrorMessage("Authentication error", "No session key or password available — cannot export.")
    tempXml.delete()
    return
}

try {
    def result = runWithIceRetry("export", omeroIceHost,
        roitoolAuthArgs(omeroKey, omeroUser, imageId, tempXml.absolutePath), omeroKey ? null : omeroPass)
    def failure = roitoolFailure(result)
    if (failure) {
        reportRoitoolFailure(failure, result, "Export", omeroUser, omeroKey != null)
        return
    }
    saveCache(result.iceHost, omeroUser, omeroKey)

    // ── Step 5: OME-XML → QuPath objects ──────────────────────────────────────
    if (clearFirst.isSelected()) {
        def existing = hierarchy.getAllObjects(false)
        if (existing) {
            print("Removing ${existing.size()} existing object(s)")
            hierarchy.removeObjects(new ArrayList(existing), false)
        }
    }

    int added = importOmeXml(tempXml, hierarchy)
    QP.fireHierarchyUpdate()
    if (added == 0) {
        Dialogs.showWarningNotification("No ROIs", "OMERO image ${imageId} has no ROIs to import.")
    } else {
        Dialogs.showInfoNotification("Success", "Imported ${added} object(s) from OMERO image ${imageId}.")
    }
} catch (Exception e) {
    Dialogs.showErrorMessage("Execution error", "Failed to run ome-omero-roitool:\n${e.message}")
} finally {
    tempXml.delete()
}

// ── OME-XML → QuPath conversion ───────────────────────────────────────────────

/**
 * Reads an OME-XML file and adds the corresponding objects to the hierarchy.
 * Returns the number of objects added.
 */
int importOmeXml(File xmlFile, hierarchy) {
    def omexml = new ServiceFactory().getInstance(OMEXMLService).createOMEXMLMetadata(xmlFile.getText("UTF-8"))
    int roiCount = omexml.getROICount()
    if (roiCount < 1) { println("No ROIs found in OME-XML."); return 0 }
    println("OME-XML contains ${roiCount} ROI(s)")

    def gf = GeometryTools.getDefaultFactory()
    def pending  = []   // [exteriors, rings, plane, props, pathClass, locked, color] for area ROIs
    def holesOf  = [:]  // link → rings of the holes that belong to that ROI
    def objects  = []

    // What the push script knew about each object. It is in the description because exports
    // drop the link between a ROI and its MapAnnotation (ADR-032). Empty for other ROIs.
    // A description a person typed, or edited until it cannot be read, is kept as text.
    def described = (0..<roiCount).collect { omexml.getROIDescription(it)?.trim() }.collect {
        if (it?.startsWith("qupath:{"))
            try { return new com.google.gson.Gson().fromJson(it.substring(7), Map) }
            catch (com.google.gson.JsonParseException e) { println("Unreadable qupath description, kept as text: ${it.take(60)}") }
        it ? ["qupath:metadata:ANNOTATION_DESCRIPTION": it] : [:] }
    def links = described*.get("qupath:link") as Set

    for (int roiIdx = 0; roiIdx < roiCount; roiIdx++) {
        def props = described[roiIdx]
        def roiName = omexml.getROIName(roiIdx)
        def holeShapes = (props["qupath:hole-shapes"] ?: "").tokenize(",")*.toInteger() as Set
        def parsedShapes = readShapes(omexml, roiIdx, gf, holeShapes)

        def exteriors = parsedShapes.exteriors, rings = parsedShapes.holes
        def link = props["qupath:link"]
        if (props["qupath:hole-of"]) {
            // If its polygon was deleted in OMERO, what is left is an Exclude like any other
            if (props["qupath:hole-of"] in links && "Exclude".equalsIgnoreCase(roiName)) {
                holesOf.computeIfAbsent(props["qupath:hole-of"], { [] }).addAll(exteriors*.ring)
                continue
            }
            props = [:]
        }
        // A QuPath object is on one plane, so a ROI drawn on several becomes one object for each
        exteriors.groupBy { it.plane }.each { plane, onPlane ->
            pending << [exteriors: onPlane*.ring, rings: rings, plane: plane, props: props,
                        roiName: roiName, color: parsedShapes.color, locked: parsedShapes.locked,
                        text: parsedShapes.text]
        }

        // Points of one uploaded object stay together
        if (link && parsedShapes.others.size() > 1 && parsedShapes.others.every { it.roi.isPoint() }) {
            def pts = parsedShapes.others
            pts[0].roi = ROIs.createPointsROI(pts.collectMany { it.roi.getAllPoints() }, pts[0].roi.getImagePlane())
            parsedShapes.others = [pts[0]]
        }
        // Other shapes map one-to-one onto objects; no hole semantics apply.
        parsedShapes.others.each { s ->
            objects << makeObject(s.roi, props, roiName, s.color, s.locked, s.text)
        }
    }

    // Put the holes back into the polygons they came from
    pending.each { p ->
        def geom = buildAreaGeometry(p.exteriors, p.rings + (holesOf[p.props["qupath:link"]] ?: []), gf)
        def roi = GeometryTools.geometryToROI(geom, p.plane)
        objects << makeObject(roi, p.props, p.roiName, p.color, p.locked, p.text)
    }

    objects.removeAll { it == null }
    if (objects) hierarchy.addObjects(objects)
    return objects.size()
}

/**
 * Pulls every shape of one OME ROI apart into area geometry rings and non-area ROIs.
 * Returns [exteriors: List<[ring: Coordinate[], plane: ImagePlane]>, holes: List<Coordinate[]>,
 *          others: List, color: Integer, locked: Boolean, text: String]
 */
Map readShapes(omexml, int roiIdx, GeometryFactory gf, Set holeShapes = []) {
    def out = [exteriors: [], holes: [], others: [],
               color: null, locked: null, text: null]
    int shapeCount = omexml.getShapeCount(roiIdx)

    for (int s = 0; s < shapeCount; s++) {
        def type = omexml.getShapeType(roiIdx, s)
        // Check the type before touching any getter: the accessors are per-type
        // (getPolygonTheC, ...), so an unmapped type would throw and abort the import.
        if (!(type in ["Polygon", "Rectangle", "Ellipse", "Line", "Polyline", "Point", "Label"])) {
            // Masks are not exported by roitool; anything else is unmapped.
            print("Skipping unsupported shape type: ${type}")
            continue
        }
        def get = { String suffix -> omexml."get${type}${suffix}"(roiIdx, s) }

        // Explicit null checks: Groovy treats 0 as falsy, so `?:` would turn channel 0 into -1.
        def cVal = get("TheC"), zVal = get("TheZ"), tVal = get("TheT")
        int c = cVal == null ? -1 : cVal.numberValue.intValue()
        int z = zVal == null ?  0 : zVal.numberValue.intValue()
        int t = tVal == null ?  0 : tVal.numberValue.intValue()
        def plane = c >= 0 ? ImagePlane.getPlaneWithChannel(c, z, t) : ImagePlane.getPlane(z, t)
        // Shape-level affine: maps shape coordinates into image coordinates (OME spec).
        // PathViewer stores rotated shapes this way; ignoring it leaves them unrotated
        // and offset.
        def at = toJtsTransform(get("Transform"))
        int othersBefore = out.others.size()

        def strokeColor = get("StrokeColor")
        if (strokeColor != null && out.color == null)
            out.color = ColorTools.packARGB(strokeColor.alpha, strokeColor.red,
                                            strokeColor.green, strokeColor.blue)
        def locked = get("Locked")
        if (locked != null && out.locked == null) out.locked = locked
        // ADR-014 maps the object name onto shape Text. PathViewer-drawn ROIs carry
        // their label there too, and have no MapAnnotation at all.
        def text = get("Text")?.toString()?.trim()
        if (text && out.text == null) out.text = text

        switch (type) {
            case "Polygon":
                def coords = parsePoints(omexml.getPolygonPoints(roiIdx, s))
                if (coords.length < 3) break
                if (at) coords = coords.collect { at.transform(it, new Coordinate()) } as Coordinate[]
                if (s in holeShapes) out.holes << coords
                else out.exteriors << [ring: coords, plane: plane]
                break

            case "Rectangle":
                double x = omexml.getRectangleX(roiIdx, s), y = omexml.getRectangleY(roiIdx, s)
                out.others << [roi: ROIs.createRectangleROI(x, y,
                        omexml.getRectangleWidth(roiIdx, s), omexml.getRectangleHeight(roiIdx, s), plane),
                    color: out.color, locked: out.locked, text: text]
                break

            case "Ellipse":
                double rx = omexml.getEllipseRadiusX(roiIdx, s), ry = omexml.getEllipseRadiusY(roiIdx, s)
                out.others << [roi: ROIs.createEllipseROI(
                        omexml.getEllipseX(roiIdx, s) - rx, omexml.getEllipseY(roiIdx, s) - ry,
                        rx * 2, ry * 2, plane),
                    color: out.color, locked: out.locked, text: text]
                break

            case "Line":
                out.others << [roi: ROIs.createLineROI(
                        omexml.getLineX1(roiIdx, s), omexml.getLineY1(roiIdx, s),
                        omexml.getLineX2(roiIdx, s), omexml.getLineY2(roiIdx, s), plane),
                    color: out.color, locked: out.locked, text: text]
                break

            case "Polyline":
                def pts = parsePoints(omexml.getPolylinePoints(roiIdx, s))
                        .collect { new Point2(it.x, it.y) }
                if (pts.size() >= 2)
                    out.others << [roi: ROIs.createPolylineROI(pts, plane),
                        color: out.color, locked: out.locked, text: text]
                break

            case "Point":
            case "Label":   // QuPath has no text object: a point with the text as its name (ADR-034)
                out.others << [roi: ROIs.createPointsROI(get("X"), get("Y"), plane),
                    color: out.color, locked: out.locked, text: text]
                break
        }
        // A rectangle/ellipse with a Transform becomes a polygon, even if it is not rotated (ADR-034)
        if (at) for (int i = othersBefore; i < out.others.size(); i++)
            out.others[i].roi = GeometryTools.geometryToROI(at.transform(out.others[i].roi.getGeometry()), plane)
    }
    return out
}

/** OME AffineTransform → JTS, or null when absent. */
AffineTransformation toJtsTransform(t) {
    if (t == null) return null
    def m = [t.a00, t.a01, t.a02, t.a10, t.a11, t.a12]
    if (m.any { it == null }) return null
    m = m.collect { it as double }
    return new AffineTransformation(m[0], m[1], m[2], m[3], m[4], m[5])
}

/** "x,y x,y ..." → Coordinate[] */
Coordinate[] parsePoints(String points) {
    if (!points) return new Coordinate[0]
    return points.trim().split(/\s+/).findAll { it }.collect { p ->
        def xy = p.split(/,/)
        new Coordinate(Double.parseDouble(xy[0]), Double.parseDouble(xy[1]))
    } as Coordinate[]
}

/**
 * Builds one (multi)polygon from exterior rings plus any interior rings, assigning
 * each hole to the exterior that contains it. Rings are closed if the source did not.
 */
Geometry buildAreaGeometry(List exteriors, List holes, GeometryFactory gf) {
    def close = { Coordinate[] c ->
        if (c.length > 1 && !c[0].equals2D(c[c.length - 1])) {
            def list = new ArrayList<Coordinate>(Arrays.asList(c))
            list.add(new Coordinate(c[0]))
            return list as Coordinate[]
        }
        return c
    }
    def holeRings = holes.collect { gf.createLinearRing(close(it)) }
    def shells = exteriors.collect { gf.createPolygon(gf.createLinearRing(close(it))) }
    // A hole belongs to the smallest outline around it: an island inside a hole can have its own
    def owner = holeRings.collect { h -> def hole = gf.createPolygon(h), at = hole.getInteriorPoint()
        shells.findAll { it.area > hole.area && GeometryFixer.fix(it).covers(at) }.min { it.area } }
    def polys = shells.collect { shellPoly ->
        def shell = shellPoly.getExteriorRing()
        def mine = holeRings.withIndex().findAll { h, i -> owner[i].is(shellPoly) }*.first()
        def poly = mine ? gf.createPolygon(shell, mine as org.locationtech.jts.geom.LinearRing[]) : shellPoly
        // Not buffer(0): on an outline that crosses itself it drops whole loops
        poly.isValid() ? poly : GeometryFixer.fix(poly)
    }
    def geom = polys.size() == 1 ? polys[0] : GeometryTools.union(polys)
    return geom.isValid() ? geom : GeometryFixer.fix(geom)
}

/** Builds an annotation or detection, from the push script's qupath:* pairs if there are any. */
PathObject makeObject(roi, Map props, String roiName, Integer color, Boolean locked,
                      String shapeText = null) {
    if (roi == null || roi.isEmpty()) return null

    // Trust the description for class and name, unless someone has changed them in OMERO since
    boolean uploaded = props["qupath:link"] != null
    boolean sameName = uploaded && (roiName ?: "") == props["qupath:roi-name"]
    boolean sameText = uploaded && (shapeText ?: "") == props["qupath:text"]
    def className = sameName ? props["qupath:class"] : null
    if (sameName) roiName = null
    if (className == null && "Exclude".equalsIgnoreCase(roiName))
        className = "Exclude"   // one spelling, so it is one class
    if (className == null && roiName != null
            && !GENERIC_ROI_NAMES.any { it.equalsIgnoreCase(roiName) })
        className = roiName
    def pathClass = className ? PathClass.fromString(className as String,
        color == null ? null : ColorTools.packRGB(ColorTools.red(color), ColorTools.green(color),
                                                  ColorTools.blue(color))) : null

    // Cells would need a second nucleus ROI; import them as plain detections.
    def obj = props["qupath:is-detection"] == "true" ?
        PathObjects.createDetectionObject(roi, pathClass) :
        PathObjects.createAnnotationObject(roi, pathClass)

    // Name: from the push script, else the shape's own Text — that is where a PathViewer
    // label such as "Hotspot1" lives
    def name = sameText ? props["qupath:name"] : shapeText
    if (name) obj.setName(name as String)
    if (pathClass == null && color != null) obj.setColor(color)
    if (locked != null) obj.setLocked(locked)
    props.each { k, v ->
        if (k.toString().startsWith("qupath:metadata:"))
            obj.getMetadata().put(k.toString().substring("qupath:metadata:".length()), v as String)
    }
    return obj
}

/**
 * Reads a batch list: one image per line, with an OMERO link (or bare image ID) in one column
 * and the output name in the first other column. A first line without an image is a header.
 * Returns [rows: [[name, id, host, baseUrl]], problems: [text]].
 */
Map parseBatchCsv(String text, Closure parseUrl) {
    def rows = [], problems = [], seen = [:]
    text.replace("\uFEFF", "").readLines().eachWithIndex { line, i ->
        def cells = (line.split(/[,\t](?=(?:[^"]*"[^"]*")*[^"]*$)/, -1) as List)
            .collect { it.trim().replaceAll(/^"|"$/, "").trim() }
        if (!cells.any()) return
        int at = cells.findIndexOf { parseUrl(it).imageId }
        if (at < 0) at = cells.findIndexOf { it ==~ /\d+/ }
        if (at < 0) { if (i > 0) problems << "line ${i + 1}: no OMERO link or image ID"; return }
        def name = cells.withIndex().find { c, k -> c && k != at }?.first()
        if (!name) { problems << "line ${i + 1}: no output name"; return }
        if (name =~ /[\\\/:*?"<>|]/ || name.startsWith(".")) { problems << "line ${i + 1}: '${name}' cannot be a file name"; return }
        if (seen[name.toLowerCase()]) { problems << "line ${i + 1}: '${name}' is already used on line ${seen[name.toLowerCase()]}"; return }
        seen[name.toLowerCase()] = i + 1
        def url = parseUrl(cells[at])
        rows << [name: name, id: url.imageId ?: cells[at], host: url.host, baseUrl: url.baseUrl]
    }
    return [rows: rows, problems: problems]
}
