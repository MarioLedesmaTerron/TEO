// Junta <nombre>_<canal>.tif en una sola imagen con canales. Es lo contrario de Abrir_separar, tiempo a tiempo.
#@ File (label="Carpeta de imagenes", style="directory") entrada
#@ File (label="Guardar en", style="directory") salida
#@ String (label="Canales, en orden y con comas", value="") canales

if (File.getName(entrada) == File.getName(salida) && File.getParent(entrada) == File.getParent(salida)) exit("Guarda en otra carpeta: aqui pisarias los originales.");
C = split(canales, ",");
if (C.length < 2 || C.length > 7) exit("Escribe entre 2 y 7 canales, separados por comas.");
setBatchMode(true);
File.makeDirectory(salida);
F = Array.sort(getFileList(entrada));
hechas = 0;
fin = "_" + String.trim(C[0]) + ".tif";
for (i = 0; i < F.length; i++) {
	if (!endsWith(F[i], fin)) continue;
	nombre = substring(F[i], 0, lengthOf(F[i]) - lengthOf(fin));
	orden = ""; talla = ""; problema = "";
	for (c = 0; c < C.length && problema == ""; c++) {
		uno = entrada + "/" + nombre + "_" + String.trim(C[c]) + ".tif";
		if (!File.exists(uno)) { problema = "falta el canal " + C[c]; continue; }
		open(uno);
		esta = "" + getWidth() + "x" + getHeight() + "x" + nSlices + ", " + bitDepth() + " bits";
		if (talla == "") talla = esta;
		if (esta != talla) problema = "los canales no coinciden (" + talla + " y " + esta + ")";
		rename("canal" + (c + 1));
		orden = orden + " c" + (c + 1) + "=canal" + (c + 1);
	}
	if (problema != "") { print("Sin juntar " + nombre + ": " + problema); close("*"); continue; }
	run("Merge Channels...", orden + " create ignore");
	saveAs("Tiff", salida + "/" + nombre + ".tif");
	close("*");
	hechas++;
}
print("Hecho. Abrir_juntar: " + hechas + " imagenes");
