// Tamano tipico de los objetos de cada imagen, en pixeles y planos: escala.csv. Mejor sobre imagenes ya limpias.
//   radio: distancia al borde en el centro de cada objeto, en la proyeccion maxima. minR y maxR son la menor y la mayor entre media y mediana.
//   altura: alto de los objetos en los cortes XZ. minZ, tras separar los que se tocan; maxZ, quitando ademas los fragmentos con una apertura.
#@ File (label="Carpeta de imagenes", style="directory") entrada
#@ File (label="Guardar escala.csv en", style="directory") salida
#@ Integer (label="Canal de los objetos", value=1, min=1) canal

setBatchMode(true);
setOption("BlackBackground", true);
File.makeDirectory(salida);
f = salida + "/escala.csv";
if (File.exists(f)) File.delete(f);
File.append("imagen,minR,maxR,minZ,de_minZ,maxZ,de_maxZ", f);
F = Array.sort(getFileList(entrada));
hechas = 0;
for (i = 0; i < F.length; i++) {
	m = toLowerCase(F[i]);
	if (!endsWith(m, ".tif") && !endsWith(m, ".tiff")) continue;
	open(entrada + "/" + F[i]);
	id = getImageID();
	Stack.getDimensions(w, h, nc, nz, nt);
	if (nc * nt > 1) {
		if (canal > nc) exit(F[i] + " tiene " + nc + " canales");
		op = "title=uno duplicate";
		if (nc > 1) op = op + " channels=" + canal;
		if (nt > 1) op = op + " frames=1";
		run("Duplicate...", op);
		b = getImageID(); selectImage(id); close(); selectImage(b); id = b;
	}
	run("Properties...", "unit=pixel pixel_width=1 pixel_height=1 voxel_depth=1");
	r = radio(id);
	R = altura(id);
	selectImage(id); close();
	File.append(File.getNameWithoutExtension(F[i]) + "," + r[0] + "," + r[1] + "," + R[0] + "," + R[1] + "," + R[2] + "," + R[3], f);
	hechas++;
	showProgress(i, F.length);
}
print("Hecho. Escala: " + hechas + " imagenes");

function mediaSenal() {
	getStatistics(area, media, minimo, maximo);
	if (maximo == 0) return 0;
	setThreshold(1, maximo);
	v = getValue("Mean limit");
	resetThreshold();
	if (minimo > 0 || v < maximo) return v;
	return 0;                       // un solo nivel de gris: ya es una mascara
}
function radio(id) {
	selectImage(id);
	if (nSlices > 1) run("Z Project...", "projection=[Max Intensity]"); else run("Duplicate...", "title=p");
	run("Subtract...", "value=" + floor(mediaSenal()));
	getStatistics(area, media, minimo, maximo);
	if (maximo == 0) { close(); return newArray(NaN, NaN); }
	setThreshold(1, maximo);
	run("Convert to Mask");
	run("Median...", "radius=1");
	run("Distance Map");
	run("Find Maxima...", "prominence=1 output=[Point Selection]");
	if (selectionType() < 0) { close(); return newArray(NaN, NaN); }
	getSelectionCoordinates(xs, ys);
	V = newArray(xs.length);
	for (k = 0; k < V.length; k++) V[k] = getPixel(xs[k], ys[k]);
	close();
	par = dos(V);
	return par;           // el lenguaje no deja devolver directamente la lista de otra funcion
}
function dos(V) {
	Array.getStatistics(V, a, b, media, de);
	Array.sort(V);
	n = V.length;
	mediana = (V[floor((n - 1) / 2)] + V[floor(n / 2)]) / 2;
	return newArray(minOf(media, mediana), maxOf(media, mediana));
}
function altura(id) {
	selectImage(id);
	if (nSlices == 1) return newArray(NaN, NaN, NaN, NaN);
	run("Reslice [/]...", "output=1 start=Top avoid");
	for (s = 1; s <= nSlices; s++) { setSlice(s); run("Subtract...", "value=" + floor(mediaSenal()) + " slice"); }
	setThreshold(1, pow(2, bitDepth()) - 1);
	run("Convert to Mask", "background=Dark black");
	run("Watershed", "stack");
	V = cajas(); n = V.length / 2;
	if (n == 0) { close(); return newArray(NaN, NaN, NaN, NaN); }
	A = Array.slice(V, 0, n); W = Array.slice(V, n);
	Array.getStatistics(A, a, b, minZ, deMin);
	Array.getStatistics(W, a, b, anchoMedio, de);
	r = floor(minOf(minZ, anchoMedio) / 2);          // medio objeto: con el tamano entero la apertura lo borraria todo
	if (r > 0) { run("Minimum...", "radius=" + r + " stack"); run("Maximum...", "radius=" + r + " stack"); }
	V = cajas(); m = V.length / 2;
	close();
	if (m == 0) return newArray(minZ, deMin, NaN, NaN);
	A = Array.slice(V, 0, m);
	Array.getStatistics(A, a, b, maxZ, deMax);
	if (n == 1) deMin = 0;
	if (m == 1) deMax = 0;
	return newArray(minZ, deMin, maxZ, deMax);
}
// Altos y anchos de todos los objetos de la pila de mascaras activa: primero los altos y luego los anchos.
function cajas() {
	A = newArray(0); W = newArray(0);
	for (s = 1; s <= nSlices; s++) {
		setSlice(s);
		getStatistics(area, media, minimo, maximo);
		if (maximo == 0) continue;
		run("Select None");
		if (minimo > 0) { A = Array.concat(A, getHeight()); W = Array.concat(W, getWidth()); continue; }
		run("Find Maxima...", "prominence=10 output=[Point Selection]");       // en una mascara, un punto por objeto
		getSelectionCoordinates(xs, ys);
		for (k = 0; k < xs.length; k++) {
			doWand(xs[k], ys[k], 0, "8-connected");
			getSelectionBounds(x, y, w, h);
			A = Array.concat(A, h); W = Array.concat(W, w);
		}
		run("Select None");
	}
	V = Array.concat(A, W);
	return V;
}
