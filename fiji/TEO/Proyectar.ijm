// Proyecciones XY y XZ de todas las imagenes de una carpeta, una por plano y con su nombre: para revisar la serie de un vistazo.
#@ File (label="Carpeta de imagenes", style="directory") entrada
#@ File (label="Guardar en", style="directory") salida
#@ String (label="Solo las que contienen", value="") contiene
#@ Integer (label="Canal", value=1, min=1) canal
#@ String (label="Proyeccion", choices={"Max Intensity", "Average Intensity", "Sum Slices"}) metodo

setBatchMode(true);
File.makeDirectory(salida);
L = imagenes(entrada, contiene);
vistas = newArray("XY", "XZ");
P = newArray(L.length); w = 0; h = 0; bits = 0;
for (v = 0; v < 2; v++) {
	for (i = 0; i < L.length; i++) {
		open(entrada + "/" + L[i]);
		proyectar(vistas[v], canal, metodo);
		if (bitDepth() == 32) run("Enhance Contrast", "saturated=0");
		P[i] = getImageID();
		w = maxOf(w * (i > 0), getWidth()); h = maxOf(h * (i > 0), getHeight()); bits = maxOf(bits * (i > 0), bitDepth());
		showProgress(v * L.length + i, 2 * L.length);
	}
	newImage("junta", "" + bits + "-bit black", w, h, L.length);
	junta = getImageID();
	for (i = 0; i < L.length; i++) {               // cada una arriba a la izquierda: las coordenadas valen para la imagen original
		selectImage(P[i]);
		if (bitDepth() != bits) run("" + bits + "-bit");
		run("Select All"); run("Copy"); a = getWidth(); b = getHeight(); close();
		selectImage(junta);
		setSlice(i + 1);
		makeRectangle(0, 0, a, b); run("Paste"); run("Select None");
		setMetadata("Label", L[i]);
	}
	saveAs("Tiff", salida + "/proyeccion_" + vistas[v] + ".tif");
	close();
}
print("Hecho. Proyectar: " + L.length + " imagenes");

function imagenes(carpeta, texto) {
	F = Array.sort(getFileList(carpeta));
	L = newArray(0);
	for (i = 0; i < F.length; i++) {
		m = toLowerCase(F[i]);
		if ((endsWith(m, ".tif") || endsWith(m, ".tiff")) && !startsWith(m, "proyeccion_") && (lengthOf(texto) == 0 || indexOf(F[i], texto) >= 0)) L = Array.concat(L, F[i]);
	}
	if (L.length == 0) exit("No hay ningun TIFF que analizar en " + carpeta);
	return L;
}

// Cambia la imagen activa por su proyeccion. En XZ, cada fila es un plano: sin interpolar.
function proyectar(vista, canal, metodo) {
	a = getImageID();
	Stack.getDimensions(w, h, nc, nz, nt);
	if (nc * nt > 1) {
		if (canal > nc) exit(getTitle() + " tiene " + nc + " canales");
		op = "title=uno duplicate";
		if (nc > 1) op = op + " channels=" + canal;
		if (nt > 1) op = op + " frames=1";
		run("Duplicate...", op);
		b = getImageID(); selectImage(a); close(); selectImage(b); a = b;
	}
	run("Properties...", "unit=pixel pixel_width=1 pixel_height=1 voxel_depth=1");
	if (vista == "XZ") {
		run("Reslice [/]...", "output=1 start=Top avoid");
		b = getImageID(); selectImage(a); close(); selectImage(b); a = b;
	}
	if (nSlices > 1) {
		run("Z Project...", "projection=[" + metodo + "]");
		b = getImageID(); selectImage(a); close(); selectImage(b);
	}
}
