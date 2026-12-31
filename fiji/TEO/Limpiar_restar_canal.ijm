// Quita de un canal lo que otro deja en el: canal - factor x otro. Los demas canales no cambian.
#@ File (label="Carpeta de imagenes", style="directory") entrada
#@ File (label="Guardar en", style="directory") salida
#@ Integer (label="Canal que se corrige", value=1, min=1) canal
#@ Integer (label="Canal que se resta", value=2, min=1) otro
#@ Double (label="Factor", value=1, min=0) factor

if (File.getName(entrada) == File.getName(salida) && File.getParent(entrada) == File.getParent(salida)) exit("Guarda en otra carpeta: aqui pisarias los originales.");
if (canal == otro) exit("Los dos canales tienen que ser distintos.");
setBatchMode(true);
File.makeDirectory(salida);
F = Array.sort(getFileList(entrada));
hechas = 0;
for (i = 0; i < F.length; i++) {
	m = toLowerCase(F[i]);
	if (!endsWith(m, ".tif") && !endsWith(m, ".tiff")) continue;
	open(entrada + "/" + F[i]);
	id = getImageID();
	Stack.getDimensions(w, h, nc, nz, nt);
	if (maxOf(canal, otro) > nc) exit(F[i] + " tiene " + nc + " canales");
	for (t = 1; t <= nt; t++) for (z = 1; z <= nz; z++) {
		Stack.setPosition(otro, z, t);
		run("Select All"); run("Copy"); run("Select None");
		newImage("resta", "" + bitDepth() + "-bit black", w, h, 1);
		run("Paste"); run("Select None");
		if (factor != 1) run("Multiply...", "value=" + factor);
		selectImage(id);
		Stack.setPosition(canal, z, t);
		imageCalculator("Subtract", id, "resta");
		selectImage("resta"); close();
	}
	selectImage(id);
	saveAs("Tiff", salida + "/" + File.getNameWithoutExtension(F[i]) + ".tif");
	close();
	hechas++;
}
print("Hecho. Limpiar_restar_canal: " + hechas + " imagenes");
