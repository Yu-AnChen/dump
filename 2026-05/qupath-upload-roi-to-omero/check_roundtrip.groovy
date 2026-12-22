/**
 * check_roundtrip.groovy — do objects survive push → OMERO → pull, three times over? (ADR-032)
 *
 *   QuPath script check_roundtrip.groovy -a <folder with both scripts>
 *
 * Runs the conversion functions of send_rois_to_omero.groovy and pull_rois_from_omero.groovy as
 * they are in that folder. OMERO is imitated by dropping what `roitool export` drops: all our IDs
 * and the link between a ROI and its MapAnnotation. No OMERO or image needed.
 */
def dir = new File((binding.hasVariable('args') && args) ? args[0] as String : ".")
def text = { String name -> new File(dir, name).getText("UTF-8").replace("\r\n", "\n") }
def push = text("send_rois_to_omero.groovy"), pull = text("pull_rois_from_omero.groovy")
def imports = (push + "\n" + pull).readLines().findAll { it.startsWith("import ") }.unique().join("\n")
def after = { String src, String marker -> int i = src.indexOf(marker); assert i > 0 : "not found: ${marker}"; src.substring(i) }
new GroovyShell(getClass().classLoader).evaluate(imports + "\nGENERIC_ROI_NAMES = ['Annotation']\n" + tests() + "\n" +
    after(push, "// ── OME-XML construction helpers") + "\n" + after(pull, "// ── OME-XML → QuPath conversion"), "roundtrip.groovy")

String tests() { return $/
def gfac = GeometryTools.getDefaultFactory()
def plane = ImagePlane.getDefaultPlane()
def sq = { double x0,double y0,double x1,double y1 -> gfac.createPolygon([[x0,y0],[x1,y0],[x1,y1],[x0,y1],[x0,y0]].collect{new Coordinate(it[0],it[1])} as Coordinate[]) }
def ann = { g, cls, name=null -> def r = g instanceof Geometry ? GeometryTools.geometryToROI(g, plane) : g
  def o = PathObjects.createAnnotationObject(r, cls ? PathClass.fromString(cls) : null); if (name) o.setName(name); o }
def det = { g, cls -> PathObjects.createDetectionObject(GeometryTools.geometryToROI(g, plane), PathClass.fromString(cls)) }
long seq = 1000
// push → what `roitool export` returns: new LSIDs, no AnnotationRef on ROIs
def pushXml = { List objs -> def ome = new OME(), sa = new StructuredAnnotations(); int n = 0
  objs.each { p -> n += addROI(p.getROI(), p, n, ome, sa); if (p.isCell() && p.hasNucleus()) n += addROI(p.getNucleusROI(), p, n, ome, sa) }
  ome.setStructuredAnnotations(sa); def f = File.createTempFile("rtrip",".ome.xml"); new XMLWriter().writeFile(f, ome, false); def t = f.getText("UTF-8"); f.delete(); t }
def viaOmero = { String xml ->
  xml = xml.replaceAll(/<AnnotationRef [^>]*\/>/, "")
  xml.replaceAll(/ ID="[^"]*"/) { " ID=\"urn:lsid:export.openmicroscopy.org:X:u_$${seq++}:1\"" } }
def pullXml = { String xml -> def f = File.createTempFile("rtrip",".ome.xml"); f.setText(xml,"UTF-8")
  def h = new qupath.lib.objects.hierarchy.PathObjectHierarchy(); def so = System.out; System.setOut(new PrintStream(new ByteArrayOutputStream()))
  try { importOmeXml(f, h) } finally { System.setOut(so); f.delete() }
  h.getAllObjects(false).findAll{it.hasROI()} as List }
def sig = { o -> def r = o.getROI(); def g = r.isArea() ? r.getGeometry() : null
  int holes = 0; if (g) for (int i=0;i<g.numGeometries;i++) holes += g.getGeometryN(i).getNumInteriorRing()
  "$${o.isDetection()?'det':'ann'} class=$${o.pathClass} name=$${o.getName()} $${g ? 'area='+Math.round(r.getArea())+' holes='+holes : r.getRoiName()+' n='+r.getNumPoints()} z=$${r.getZ()} t=$${r.getT()}$${o.getMetadata() ? ' meta='+o.getMetadata() : ''}$${o.isCell()?' CELL':''}$${o.getMeasurements() ? ' meas='+o.getMeasurements() : ''}".toString() }
def holed = { a, h -> a.difference(h) }
def withMeta = { o -> o.getMetadata().put("note","x"); o }
def cases = [
 "Polygon with a hole"                         : [ann(holed(sq(0,0,100,100), sq(25,25,75,75)), "Stroma", "A")],
 "Hole, and another region filling it"         : [ann(holed(sq(0,0,100,100), sq(25,25,75,75)), "Stroma", "A"), ann(sq(25,25,75,75), "Tumor", "B")],
 "Hole, and a big region around everything"    : [ann(holed(sq(0,0,100,100), sq(25,25,75,75)), "Stroma", "A"), ann(sq(-50,-50,200,200), "Tissue", "T")],
 "Island inside a hole (one object)"           : [ann(holed(sq(0,0,100,100), sq(25,25,75,75)).union(sq(40,40,60,60)), "Stroma", "A")],
 "Island that has its own hole"                 : [ann(holed(sq(0,0,100,100), sq(20,20,80,80)).union(holed(sq(30,30,70,70), sq(45,45,55,55))), "Stroma", "A")],
 "Two holed objects, plus a region over a hole" : [ann(holed(sq(0,0,100,100), sq(25,25,75,75)), "Stroma", "A"), ann(holed(sq(30,30,70,70), sq(45,45,55,55)), "Tumor", "B"), ann(sq(48,48,52,52), "Exclude", "x")],
 "Drawn Exclude, labelled"                     : [ann(sq(0,0,100,100), "Include", "core"), ann(sq(10,10,40,40), "Exclude", "Exclude, necrosis")],
 "Exclude rectangle, no label"                 : [ann(ROIs.createRectangleROI(1,2,30,40,plane), "Exclude")],
 "Exclude that itself has a hole"              : [ann(holed(sq(0,0,100,100), sq(25,25,75,75)), "Exclude", "ring")],
 "Named 'Exclude', no class"                   : [ann(sq(0,0,100,100), "Include", "core"), ann(sq(10,10,40,40), null, "Exclude")],
 "Class, no name"                              : [ann(sq(0,0,10,10), "Stroma")],
 "Name, no class"                              : [ann(sq(0,0,10,10), null, "region A")],
 "Class 'Tumor: Positive'"                     : [ann(sq(0,0,10,10), "Tumor: Positive", "t")],
 "Detection"                                   : [det(sq(0,0,10,10), "Tumor")],
 "Metadata"                                    : [withMeta(ann(sq(0,0,10,10), "Tumor", "m"))],
 "Three points in one object"                  : [ann(ROIs.createPointsROI([new Point2(1,1),new Point2(2,2),new Point2(3,3)], plane), "Tumor", "p")],
 "Description, Z and T"                        : [ann(ROIs.createRectangleROI(1, 2, 30, 40, ImagePlane.getPlane(5, 2)), "Tumor", "z").with { it.setDescription("my note"); it }],
 "Ellipse"                                     : [ann(ROIs.createEllipseROI(5,5,20,10,plane), "Tumor", "e")],
]

int failed = 0
def report = { String label, List want, List got ->
    want = want.collect(sig).sort(); got = got.collect(sig).sort()
    if (want == got) println "OK    $${label}"
    else { failed++; println "FAIL  $${label}\n        want $${want}\n        got  $${got}" } }
["exclude", "union"].each { mode -> HOLE_MODE = mode
    cases.each { name, objs -> def cur = objs
        3.times { cur = pullXml(viaOmero(pushXml(cur))) }
        report("[$${mode}] $${name}, 3 rounds", objs, cur) } }
HOLE_MODE = "exclude"

// Changes made in OMERO after the upload win over what the push script wrote down
def area = holed(sq(0, 0, 100, 100), sq(25, 25, 75, 75))
def up = viaOmero(pushXml([ann(area, "Include", "core")]))
report("Class changed in OMERO", [ann(area, "Tumor", "core")], pullXml(up.replace('Name="Include"', 'Name="Tumor"')))
report("Label changed in OMERO", [ann(area, "Include", "new")], pullXml(up.replace('Text="core"', 'Text="new"')))
report("Polygon deleted in OMERO, its hole is left", [ann(sq(25, 25, 75, 75), "Exclude", "core")],
    pullXml(up.replaceFirst(/(?s)<ROI [^>]*Name="Include".*?<\/ROI>/, "")))
if (failed) throw new IllegalStateException("$${failed} round trip(s) failed")
println "all round trips OK"
/$ }
