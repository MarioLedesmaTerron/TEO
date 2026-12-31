// Mediana, apertura (minimo y maximo), contraste y fondo, plano a plano. Poner 0 o 'nada' quita ese paso.
// Contraste y fondo cambian cada plano por separado: sirve para segmentar, no para comparar intensidades.
#@ File (label="Carpeta de imagenes", style="directory") entrada
#@ File (label="Guardar en", style="directory") salida
#@ Integer (label="Canal que se limpia (0 = todos)", value=0, min=0) canal
#@ Double (label="Mediana: radio", value=3, min=0) mediana
#@ Double (label="Apertura: radio", value=0, min=0) apertura
#@ Double (label="Contraste: % saturado", value=0.1, min=0) saturado
#@ String (label="Fondo que se resta", choices={"media", "mediana", "debil", "nada"}) fondo
#@ Integer (label="Tramos de Z para el fondo (0 = cada plano el suyo)", value=0, min=0) tramos

if (File.getName(entrada) == File.getName(salida) && File.getParent(entrada) == File.getParent(salida)) exit("Guarda en otra carpeta: aqui pisarias los originales.");
setBatchMode(true);
File.makeDirectory(salida);
F = Array.sort(getFileList(entrada));
hechas = 0;
for (i = 0; i < F.length; i++) {
	m = toLowerCase(F[i]);
	if (!endsWith(m, ".tif") && !endsWith(m, ".tiff")) continue;
	open(entrada + "/" + F[i]);
	if (bitDepth() != 8 && bitDepth() != 16) exit(F[i] + " es de " + bitDepth() + " bits: conviertela antes a 8 o 16.");
	id = getImageID();
	Stack.getDimensions(w, h, nc, nz, nt);
	if (canal > nc) exit(F[i] + " tiene " + nc + " canales");
	for (t = 1; t <= nt; t++) for (c = 1; c <= nc; c++) {
		if (canal > 0 && c != canal) continue;
		for (z = 1; z <= nz; z++) {
			sacar(id, c, z, t);          // en una copia del plano: con varios canales, Fiji ignora 'normalize' sin avisar
			if (mediana > 0) run("Median...", "radius=" + mediana);
			if (apertura > 0) { run("Minimum...", "radius=" + apertura); run("Maximum...", "radius=" + apertura); }
			if (saturado > 0) run("Enhance Contrast...", "saturated=" + saturado + " normalize");
			if (fondo != "nada" && tramos == 0) restar(nivel(fondo));
			run("Select All"); run("Copy"); close();
			ir(id, c, z, t); run("Select All"); run("Paste"); run("Select None");
		}
		if (fondo != "nada" && tramos > 0) for (k = 0; k < tramos; k++) {        // un nivel por tramo, sacado de su proyeccion maxima
			z0 = 1 + floor(k * nz / tramos); z1 = floor((k + 1) * nz / tramos);
			if (z1 < z0) continue;
			newImage("maximo", "" + bitDepth() + "-bit black", w, h, 1);
			for (z = z0; z <= z1; z++) {
				sacar(id, c, z, t);
				imageCalculator("Max", "maximo", "plano");
				selectImage("plano"); close();
			}
			selectImage("maximo"); v = nivel(fondo); close();
			for (z = z0; z <= z1; z++) { ir(id, c, z, t); restar(v); }
		}
	}
	selectImage(id);
	saveAs("Tiff", salida + "/" + File.getNameWithoutExtension(F[i]) + ".tif");
	close();
	hechas++;
	showProgress(i, F.length);
}
print("Hecho. Limpiar: " + hechas + " imagenes");

function ir(id, c, z, t) {
	selectImage(id);
	if (Stack.isHyperstack) Stack.setPosition(c, z, t); else setSlice(z);
}
// Copia de un plano en una imagen nueva, 'plano'.
function sacar(id, c, z, t) {
	ir(id, c, z, t);
	run("Select All"); run("Copy"); run("Select None");
	newImage("plano", "" + bitDepth() + "-bit black", getWidth(), getHeight(), 1);
	run("Paste"); run("Select None");
}
function restar(v) { if (v > 0) run("Subtract...", "value=" + round(v) + " slice"); }
// Nivel del fondo de la imagen activa, contando solo los pixeles con senal.
function nivel(tipo) {
	getStatistics(area, media, minimo, maximo);
	if (maximo == 0) return 0;
	setThreshold(1, maximo);
	if (tipo == "mediana") v = getValue("Median limit"); else v = getValue("Mean limit");
	if (tipo == "debil") { setThreshold(1, maxOf(1, floor(v))); v = getValue("Mean limit"); }     // la media de los que estan por debajo de la media
	resetThreshold();
	if (isNaN(v)) return 0;
	return v;
}
