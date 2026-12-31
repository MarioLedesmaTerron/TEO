// Mascara de los objetos (todo lo que supera el umbral), con un corte de cuenca (Watershed) entre los que se tocan. Sale en 8 bits: 0 y 255.
#@ File (label="Carpeta de imagenes, ya limpias", style="directory") entrada
#@ File (label="Guardar en", style="directory") salida
#@ Integer (label="Canal de los objetos", value=1, min=1) canal
#@ Integer (label="Umbral: intensidad mayor que", value=0, min=0) umbral
#@ Boolean (label="Rellenar agujeros", value=true) rellenar

if (File.getName(entrada) == File.getName(salida) && File.getParent(entrada) == File.getParent(salida)) exit("Guarda en otra carpeta: aqui pisarias los originales.");
setBatchMode(true);
setOption("BlackBackground", true);
File.makeDirectory(salida);
F = Array.sort(getFileList(entrada));
hechas = 0;
for (i = 0; i < F.length; i++) {
	m = toLowerCase(F[i]);
	if (!endsWith(m, ".tif") && !endsWith(m, ".tiff")) continue;
	open(entrada + "/" + F[i]);
	id = getImageID();
	Stack.getDimensions(w, h, nc, nz, nt);
	if (nc > 1) {
		if (canal > nc) exit(F[i] + " tiene " + nc + " canales");
		run("Duplicate...", "title=uno duplicate channels=" + canal);
		b = getImageID(); selectImage(id); close(); selectImage(b);
	}
	setThreshold(umbral + 1, pow(2, bitDepth()) - 1);
	run("Convert to Mask", "background=Dark black");
	if (rellenar) run("Fill Holes", "stack");
	run("Watershed", "stack");
	saveAs("Tiff", salida + "/" + File.getNameWithoutExtension(F[i]) + ".tif");
	close();
	hechas++;
}
print("Hecho. Segmentar: " + hechas + " imagenes");
