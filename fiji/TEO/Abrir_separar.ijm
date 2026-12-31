// Un archivo por tiempo y canal: <nombre>_t001_<canal>.tif, y metadatos.csv con las dimensiones y la escala.
// Usa la imagen activa (vale una pila virtual, para archivos enormes); si no hay ninguna, abre 'archivo'.
// Si se interrumpe, al repetirla sigue donde estaba.
#@ File (label="Archivo", required=false, persist=false) archivo
#@ File (label="Guardar en", style="directory") salida
#@ String (label="Nombres de los canales, en orden y con comas", value="") canales
#@ Integer (label="Primer tiempo", value=1, min=1) desde

if (nImages == 0) open(archivo);
setBatchMode(true);
id = getImageID();
nombre = File.getNameWithoutExtension(getTitle());
if (startsWith(nombre, "Untitled")) exit("Guarda la imagen con un nombre antes de separarla.");
Stack.getDimensions(ancho, alto, nc, nz, nt);
getVoxelSize(dx, dy, dz, unidad);
dt = Stack.getFrameInterval();
bits = bitDepth();
C = newArray(nc);
for (c = 0; c < nc; c++) C[c] = "c" + (c + 1);
if (lengthOf(canales) > 0) {
	C = split(canales, ",");
	if (C.length != nc) exit("La imagen tiene " + nc + " canales y has dado " + C.length + " nombres.");
}
File.makeDirectory(salida);
f = salida + "/metadatos.csv";
if (!File.exists(f)) File.append("nombre,ancho,alto,planos,canales,tiempos,bits,dx,dy,dz,unidad,dt", f);
if (unidad == getInfo("micrometer.abbreviation")) unidad = "um";
File.append(nombre + "," + ancho + "," + alto + "," + nz + "," + String.join(C, " ") + "," + nt + "," + bits + "," + dx + "," + dy + "," + dz + "," + unidad + "," + dt, f);
hechos = 0;
for (t = desde; t <= nt; t++) {
	for (c = 1; c <= nc; c++) {
		sale = salida + "/" + nombre + "_t" + IJ.pad(t, 3) + "_" + String.trim(C[c - 1]) + ".tif";
		if (File.exists(sale)) continue;
		selectImage(id);
		op = "title=trozo duplicate";
		if (nc > 1) op = op + " channels=" + c;
		if (nt > 1) op = op + " frames=" + t;
		run("Duplicate...", op);
		saveAs("Tiff", sale);
		close();
		hechos++;
	}
	showProgress(t, nt);
}
print("Hecho. Abrir_separar: " + hechos + " archivos nuevos en " + salida);
