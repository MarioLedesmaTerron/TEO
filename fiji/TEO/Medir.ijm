// Una fila por seccion y plano: area, centro, elipse (con el area de la seccion) e intensidad media de cada canal. Sale secciones.csv.
// La mascara tiene que llamarse igual que su imagen. Coordenadas en pixeles y planos, contados desde 0. El angulo va del eje x hacia abajo, en grados.
#@ File (label="Carpeta de imagenes", style="directory") entrada
#@ File (label="Carpeta de mascaras (de Segmentar)", style="directory") mascaras
#@ File (label="Guardar secciones.csv en", style="directory") salida
#@ Integer (label="Area minima (pixeles)", value=0, min=0) minimo

setBatchMode(true);
setOption("BlackBackground", true);
File.makeDirectory(salida);
f = salida + "/secciones.csv";
if (File.exists(f)) File.delete(f);
F = Array.sort(getFileList(entrada));
var f, canales = 0;
total = 0;
texto = "";
for (i = 0; i < F.length; i++) {
	m = toLowerCase(F[i]);
	if ((!endsWith(m, ".tif") && !endsWith(m, ".tiff")) || startsWith(m, "proyeccion_")) continue;
	nombre = File.getNameWithoutExtension(F[i]);
	otra = mascaras + "/" + nombre + ".tif";
	if (!File.exists(otra)) { print("Sin mascara: " + F[i]); continue; }
	open(otra);
	run("Properties...", "unit=pixel pixel_width=1 pixel_height=1 voxel_depth=1");
	mas = getImageID(); a = getWidth(); b = getHeight(); planos = nSlices;
	setThreshold(1, pow(2, bitDepth()) - 1);
	run("Convert to Mask", "background=Dark black");
	run("Fill Holes", "stack");
	open(entrada + "/" + F[i]);
	id = getImageID();
	run("Properties...", "unit=pixel pixel_width=1 pixel_height=1 voxel_depth=1");
	Stack.getDimensions(w, h, nc, nz, nt);
	if (a != w || b != h || planos != nz * nt) exit(nombre + ": la mascara y la imagen no tienen el mismo tamano");
	canales = maxOf(canales, nc);
	for (p = 1; p <= planos; p++) {
		selectImage(mas);
		setSlice(p);
		run("Select None");
		getStatistics(area, media, menor, mayor);
		if (mayor == 0) continue;
		if (menor > 0) { xs = newArray(1); ys = newArray(1); }
		else { run("Find Maxima...", "prominence=10 output=[Point Selection]"); getSelectionCoordinates(xs, ys); }
		n = xs.length;
		orden = newArray(n); filas = newArray(n);
		for (k = 0; k < n; k++) {
			selectImage(mas);
			doWand(xs[k], ys[k], 0, "8-connected");
			getSelectionBounds(x, y, ancho, alto);
			while (!selectionContains(x, y)) x++;             // primer pixel del objeto: da el orden, igual que en Python
			orden[k] = y * w + x;
			area = getValue("Area");
			filas[k] = "";
			if (area < minimo) continue;
			filas[k] = "" + area + "," + d2s(getValue("X") - 0.5, 4) + "," + d2s(getValue("Y") - 0.5, 4) + "," + d2s(getValue("Major"), 4) + "," + d2s(getValue("Minor"), 4) + "," + d2s((180 - getValue("Angle")) % 180, 4);
			selectImage(id);
			for (c = 1; c <= nc; c++) {
				if (nc * nt > 1) Stack.setPosition(c, 1 + (p - 1) % nz, 1 + floor((p - 1) / nz)); else setSlice(p);
				run("Restore Selection");
				filas[k] = filas[k] + "," + d2s(getValue("Mean"), 4);
			}
		}
		P = Array.rankPositions(orden);
		s = 0;
		for (k = 0; k < n; k++) {
			if (filas[P[k]] == "") continue;
			s++;
			texto = texto + nombre + "," + floor((p - 1) / nz) + "," + ((p - 1) % nz) + "," + s + "," + filas[P[k]] + "\n";
		}
		total = total + s;
		if (lengthOf(texto) > 50000) { guardar(texto); texto = ""; }
	}
	close("*");
	showProgress(i, F.length);
}
if (total == 0) exit("No hay nada que medir: ninguna imagen tiene una mascara con objetos y el mismo nombre");
guardar(texto);
print("Hecho. Medir: " + total + " secciones");

function guardar(texto) {
	if (!File.exists(f)) {
		cabeza = "imagen,t,z,seccion,area,x,y,A,B,angulo";
		for (c = 1; c <= canales; c++) cabeza = cabeza + ",media_c" + c;
		File.append(cabeza, f);
	}
	if (lengthOf(texto) > 0) File.append(substring(texto, 0, lengthOf(texto) - 1), f);
}
